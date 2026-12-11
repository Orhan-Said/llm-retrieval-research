// mcp-vault: a read-only MCP server for an Obsidian-style vault.
//
//   node src/server.ts --vault ../data/vault/S                 (stdio)
//   node src/server.ts --vault ../data/vault/S --http 8765     (Streamable HTTP on 127.0.0.1)
//   ... --tools search_notes,read_note                         (expose only some tools)
//   ... --instance <token>     (echoed by /health, so a client can tell it reached this process)
//   ... --exit-with-stdin      (exit when stdin closes, so the server dies with the process that started it)

import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { registerTools, TOOL_NAMES, type ToolName } from "./tools.ts";
import { Vault } from "./vault.ts";

const MAX_BODY = 1_000_000;

const { values } = parseArgs({
  options: {
    vault: { type: "string" },
    http: { type: "string" },
    tools: { type: "string" },
    instance: { type: "string" },
    "exit-with-stdin": { type: "boolean" },
  },
});

if (!values.vault) {
  console.error("usage: node src/server.ts --vault <directory> [--http <port>] [--tools a,b]");
  process.exit(2);
}

const enabled: ToolName[] = values.tools
  ? values.tools.split(",").map((t) => t.trim()).filter((t): t is ToolName => (TOOL_NAMES as readonly string[]).includes(t))
  : [...TOOL_NAMES];
if (enabled.length === 0) {
  console.error(`--tools matched nothing. Known tools: ${TOOL_NAMES.join(", ")}`);
  process.exit(2);
}

const vault = new Vault(resolve(values.vault));
const instance = values.instance ?? null;

if (values["exit-with-stdin"]) {
  // The parent holds the other end of stdin. When it exits, even when it is killed,
  // stdin reaches its end and the server goes too, instead of keeping the port.
  process.stdin.on("end", () => process.exit(0));
  process.stdin.resume();
}

function makeServer(): McpServer {
  const server = new McpServer({ name: "mcp-vault", version: "0.1.0" });
  registerTools(server, vault, enabled);
  return server;
}

function readBody(req: IncomingMessage): Promise<unknown> {
  return new Promise((done, fail) => {
    let size = 0;
    const parts: Buffer[] = [];
    req.on("data", (part: Buffer) => {
      size += part.length;
      if (size > MAX_BODY) {
        fail(new Error("request body too large"));
        req.destroy();
        return;
      }
      parts.push(part);
    });
    req.on("end", () => {
      try {
        done(JSON.parse(Buffer.concat(parts).toString("utf8")));
      } catch {
        fail(new Error("request body is not JSON"));
      }
    });
    req.on("error", fail);
  });
}

function reply(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(body));
}

if (values.http) {
  const port = Number(values.http);
  const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
  const origins = new Set([...hosts].map((host) => `http://${host}`));
  const http = createServer(async (req, res) => {
    // Loopback only, and the Host header must name it: a web page in a browser on
    // this machine must not be able to reach the vault by DNS rebinding.
    if (!hosts.has(req.headers.host ?? "")) return reply(res, 403, { error: "forbidden host" });
    // A browser adds Origin to cross-site requests. The MCP specification requires it
    // to be validated; clients that are not browsers send none.
    const origin = req.headers.origin;
    if (origin !== undefined && !origins.has(origin)) return reply(res, 403, { error: "forbidden origin" });
    if (req.url === "/health") return reply(res, 200, { ok: true, notes: vault.notes.size, chunks: vault.chunkCount, tools: enabled, instance });
    if (req.url !== "/mcp") return reply(res, 404, { error: "not found" });
    if (req.method !== "POST") {
      res.setHeader("allow", "POST");
      return reply(res, 405, { jsonrpc: "2.0", error: { code: -32000, message: "Method not allowed" }, id: null });
    }
    try {
      const body = await readBody(req);
      // Stateless: a fresh server and transport per request, nothing kept between calls.
      const server = makeServer();
      const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
      res.on("close", () => {
        void transport.close();
        void server.close();
      });
      await server.connect(transport);
      await transport.handleRequest(req, res, body);
    } catch (error) {
      if (!res.headersSent) reply(res, 400, { jsonrpc: "2.0", error: { code: -32700, message: String((error as Error).message) }, id: null });
    }
  });
  http.on("error", (error: NodeJS.ErrnoException) => {
    // Most often EADDRINUSE: say so plainly and stop, rather than leave a client
    // talking to whatever already holds the port.
    console.error(`mcp-vault: cannot listen on 127.0.0.1:${port}: ${error.code ?? ""} ${error.message}`);
    process.exit(1);
  });
  http.listen(port, "127.0.0.1", () => {
    console.error(`mcp-vault: ${vault.notes.size} notes, ${vault.chunkCount} chunks, http://127.0.0.1:${port}/mcp`);
  });
} else {
  await makeServer().connect(new StdioServerTransport());
  console.error(`mcp-vault: ${vault.notes.size} notes, ${vault.chunkCount} chunks, stdio`);
}

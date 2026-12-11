import { expect, test, type APIRequestContext } from "@playwright/test";
import { FULL, RESTRICTED } from "../playwright.config.ts";

// Expected values come from data/vault/S, which is generated from a fixed seed
// and committed, so they are literals and not recomputed from the server.

const url = (port: number, path = "/mcp") => `http://127.0.0.1:${port}${path}`;
const HEADERS = { accept: "application/json, text/event-stream" };

async function rpc(request: APIRequestContext, method: string, params: object = {}, port = FULL) {
  const response = await request.post(url(port), {
    headers: HEADERS,
    data: { jsonrpc: "2.0", id: 1, method, params },
  });
  expect(response.status()).toBe(200);
  return (await response.json()) as { result?: any; error?: any };
}

async function call(request: APIRequestContext, name: string, args: object = {}, port = FULL) {
  const { result } = await rpc(request, "tools/call", { name, arguments: args }, port);
  return { text: result.content[0].text as string, isError: result.isError === true };
}

test("health reports the vault that was loaded", async ({ request }) => {
  const body = await (await request.get(url(FULL, "/health"))).json();
  expect(body.notes).toBe(395);
  expect(body.tools).toHaveLength(7);
});

test("initialize identifies the server", async ({ request }) => {
  const { result } = await rpc(request, "initialize", {
    protocolVersion: "2025-06-18",
    capabilities: {},
    clientInfo: { name: "playwright", version: "0" },
  });
  expect(result.serverInfo).toEqual({ name: "mcp-vault", version: "0.1.0" });
});

test("every tool is listed and marked read-only", async ({ request }) => {
  const { result } = await rpc(request, "tools/list");
  const names = result.tools.map((t: { name: string }) => t.name).sort();
  expect(names).toEqual([
    "get_backlinks", "get_links", "list_notes", "query_frontmatter", "read_note", "search_notes", "vault_overview",
  ]);
  for (const tool of result.tools) expect(tool.annotations.readOnlyHint).toBe(true);
});

test("--tools restricts what a client can see and call", async ({ request }) => {
  const { result } = await rpc(request, "tools/list", {}, RESTRICTED);
  expect(result.tools.map((t: { name: string }) => t.name).sort()).toEqual(["read_note", "search_notes"]);
  const blocked = await call(request, "get_backlinks", { title: "braebru-notifier" }, RESTRICTED);
  expect(blocked.isError).toBe(true);
});

test("read_note returns the note with its frontmatter", async ({ request }) => {
  const note = await call(request, "read_note", { title: "Kofi Delacroix" });
  expect(note.isError).toBe(false);
  expect(note.text).toContain("[Kofi Delacroix]\n---\ntype: person");
  expect(note.text).toContain("Works out of the [[Zaetroth Office]]");
});

test("read_note on a partial title fails and suggests the full one", async ({ request }) => {
  const note = await call(request, "read_note", { title: "Kofi" });
  expect(note.isError).toBe(true);
  expect(note.text).toBe('No note is titled "Kofi". Closest titles: Kofi Delacroix.');
});

test("a title is never treated as a path", async ({ request }) => {
  const note = await call(request, "read_note", { title: "../../../../etc/passwd" });
  expect(note.isError).toBe(true);
  expect(note.text).not.toContain("root:");
});

test("search ranks the note that is named in the question first", async ({ request }) => {
  const found = await call(request, "search_notes", { query: "What was the root cause of INC-1083?", limit: 3 });
  expect(found.text.startsWith("[INC-1083]\n")).toBe(true);
  expect(found.text.split("\n\n---\n\n")).toHaveLength(3);
});

test("search treats FTS5 operators in a query as plain words", async ({ request }) => {
  const found = await call(request, "search_notes", { query: 'x" OR title:* NEAR(' });
  expect(found.isError).toBe(false);
});

test("an empty query is rejected by the schema", async ({ request }) => {
  const found = await call(request, "search_notes", { query: "" });
  expect(found.isError).toBe(true);
  expect(found.text).toContain("Input validation error");
});

test("get_backlinks finds the notes that mention a component", async ({ request }) => {
  const back = await call(request, "get_backlinks", { title: "braebru-notifier" });
  expect(back.text.split("\n")[0]).toBe("4 notes link to [braebru-notifier]:");
  for (const source of ["INC-1160", "Project Beibrelt", "Project Klupeiskem", "Project Paegatrus"]) {
    expect(back.text).toContain(`- [${source}]: `);
  }
});

test("get_links lists a project's outgoing links in order", async ({ request }) => {
  const links = await call(request, "get_links", { title: "Project Beibrelt" });
  expect(links.text.split("\n").slice(0, 4)).toEqual([
    "[Project Beibrelt] links to 11 notes:", "- [Team Stidrelt]", "- [Ines Ivanov]", "- [Willa Faulkner]",
  ]);
});

test("list_notes filters by type and counts beyond the limit", async ({ request }) => {
  const listed = await call(request, "list_notes", { type: "incident", limit: 3 });
  expect(listed.text.split("\n")).toEqual([
    "45 notes match, first 3 shown:", "- [INC-1003] (incident)", "- [INC-1004] (incident)", "- [INC-1005] (incident)",
  ]);
});

test("query_frontmatter combines conditions and sorts by date", async ({ request }) => {
  const rows = await call(request, "query_frontmatter", {
    type: "incident",
    where: [
      { field: "severity", op: "eq", value: "SEV1" },
      { field: "date", op: "gte", value: "2024-01-01" },
    ],
    select: ["date", "component"],
    sort_by: "date",
  });
  expect(rows.text.split("\n")).toEqual([
    "4 notes match:",
    "- [INC-1124] date: 2024-03-03 | component: piolem-courier",
    "- [INC-1098] date: 2024-03-15 | component: triofol-monitor",
    "- [INC-1029] date: 2024-07-11 | component: kioheilt-archive",
    "- [INC-1175] date: 2025-06-05 | component: drasae-indexer",
  ]);
});

test("query_frontmatter compares numbers as numbers", async ({ request }) => {
  const rows = await call(request, "query_frontmatter", {
    type: "office",
    where: [{ field: "opened", op: "lt", value: "2012" }],
    select: ["opened"],
    sort_by: "opened",
  });
  expect(rows.text.split("\n")).toEqual([
    "3 notes match:",
    "- [Treskelt Office] opened: 2009",
    "- [Zaetroth Office] opened: 2009",
    "- [Fulibres Office] opened: 2010",
  ]);
});

test("vault_overview counts notes by type", async ({ request }) => {
  const overview = await call(request, "vault_overview");
  expect(overview.text).toContain("395 notes.");
  expect(overview.text).toContain("- incident: 45 notes; fields: type, date, severity, component, tags");
});

test("a request whose Host is not loopback is refused", async ({ request }) => {
  const response = await request.get(url(FULL, "/health"), { headers: { host: "evil.example" } });
  expect(response.status()).toBe(403);
});

test("a request sent by a page on another site is refused", async ({ request }) => {
  const response = await request.post(url(FULL), {
    headers: { ...HEADERS, origin: "https://evil.example" },
    data: { jsonrpc: "2.0", id: 1, method: "tools/list", params: {} },
  });
  expect(response.status()).toBe(403);
  expect(await response.json()).toEqual({ error: "forbidden origin" });
});

test("a request from a page served on loopback is answered", async ({ request }) => {
  const response = await request.get(url(FULL, "/health"), { headers: { origin: `http://localhost:${FULL}` } });
  expect(response.status()).toBe(200);
  expect((await response.json()).notes).toBe(395);
});

test("GET on the MCP endpoint is not allowed", async ({ request }) => {
  expect((await request.get(url(FULL))).status()).toBe(405);
});

test("a body that is not JSON gets a JSON-RPC parse error", async ({ request }) => {
  const response = await request.post(url(FULL), {
    headers: { ...HEADERS, "content-type": "application/json" },
    data: Buffer.from("{not json"),
  });
  expect(response.status()).toBe(400);
  expect((await response.json()).error.code).toBe(-32700);
});

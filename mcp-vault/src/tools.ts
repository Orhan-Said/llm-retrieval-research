// The vault's tools. All of them only read. Notes are looked up by title in a
// map built at start, so a tool argument never becomes a file path.

import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { z } from "zod";
import { unlink, type Note, type Vault } from "./vault.ts";

type Result = { content: { type: "text"; text: string }[]; isError?: boolean };

const text = (body: string): Result => ({ content: [{ type: "text", text: body }] });
const failure = (body: string): Result => ({ content: [{ type: "text", text: body }], isError: true });
const READ_ONLY = { readOnlyHint: true, openWorldHint: false };

export const TOOL_NAMES = [
  "search_notes",
  "read_note",
  "get_links",
  "get_backlinks",
  "list_notes",
  "query_frontmatter",
  "vault_overview",
] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

const OPS = ["eq", "ne", "contains", "gt", "gte", "lt", "lte"] as const;
type Op = (typeof OPS)[number];

function missing(vault: Vault, title: string): Result {
  const near = vault.suggest(title);
  const hint = near.length ? ` Closest titles: ${near.join("; ")}.` : "";
  return failure(`No note is titled "${title}".${hint}`);
}

/** Frontmatter value as plain text: links unwrapped, lists joined with "; ". */
function plain(value: unknown): string {
  return Array.isArray(value) ? value.map(unlink).join("; ") : unlink(value);
}

function compare(actual: unknown, op: Op, wanted: string): boolean {
  const values = Array.isArray(actual) ? actual.map(unlink) : [unlink(actual)];
  const test = (a: string): boolean => {
    const [x, y] = [Number(a), Number(wanted)];
    const numeric = a !== "" && wanted !== "" && !Number.isNaN(x) && !Number.isNaN(y);
    const order = numeric ? x - y : a.localeCompare(wanted);
    switch (op) {
      case "eq": return numeric ? x === y : a.toLowerCase() === wanted.toLowerCase();
      case "ne": return numeric ? x !== y : a.toLowerCase() !== wanted.toLowerCase();
      case "contains": return a.toLowerCase().includes(wanted.toLowerCase());
      case "gt": return order > 0;
      case "gte": return order >= 0;
      case "lt": return order < 0;
      case "lte": return order <= 0;
    }
  };
  return op === "ne" ? values.every(test) : values.some(test);
}

export function registerTools(server: McpServer, vault: Vault, enabled: readonly ToolName[]): void {
  const on = (name: ToolName): boolean => enabled.includes(name);

  if (on("search_notes")) {
    server.registerTool(
      "search_notes",
      {
        title: "Search notes",
        description:
          "Keyword search (BM25) over the text of all notes. Returns the best-matching passages, each headed by its note title in [brackets]. Use distinctive words: names, identifiers, rare terms.",
        inputSchema: {
          query: z.string().min(1).describe("Words to look for"),
          limit: z.number().int().min(1).max(20).default(5).describe("Passages to return"),
        },
        annotations: READ_ONLY,
      },
      async ({ query, limit }) => {
        const hits = vault.search(query, limit);
        if (hits.length === 0) return text("No matches.");
        return text(hits.map((h) => `[${h.title}]\n${h.text}`).join("\n\n---\n\n"));
      },
    );
  }

  if (on("read_note")) {
    server.registerTool(
      "read_note",
      {
        title: "Read a note",
        description: "Return the full Markdown of one note, frontmatter included, by its exact title.",
        inputSchema: { title: z.string().min(1).describe("Exact note title, without .md") },
        annotations: READ_ONLY,
      },
      async ({ title }) => {
        const note = vault.notes.get(title);
        return note ? text(`[${note.title}]\n${note.text}`) : missing(vault, title);
      },
    );
  }

  if (on("get_links")) {
    server.registerTool(
      "get_links",
      {
        title: "Outgoing links",
        description: "List the notes that a note links to, with the label shown in the text when it differs from the title.",
        inputSchema: { title: z.string().min(1).describe("Exact note title") },
        annotations: READ_ONLY,
      },
      async ({ title }) => {
        const note = vault.notes.get(title);
        if (!note) return missing(vault, title);
        const lines = note.links.map((l) => `- [${l.target}]${l.label ? ` (shown as "${l.label}")` : ""}`);
        return text(`[${title}] links to ${lines.length} notes:\n${lines.join("\n")}`);
      },
    );
  }

  if (on("get_backlinks")) {
    server.registerTool(
      "get_backlinks",
      {
        title: "Backlinks",
        description: "List the notes that link to a note, each with the line in which the link appears. This finds mentions that the note itself does not record.",
        inputSchema: { title: z.string().min(1).describe("Exact note title") },
        annotations: READ_ONLY,
      },
      async ({ title }) => {
        if (!vault.notes.has(title)) return missing(vault, title);
        const found = vault.backlinks.get(title) ?? [];
        const lines = found.map((b) => `- [${b.source}]: ${b.line}`);
        return text(`${found.length} notes link to [${title}]:\n${lines.join("\n")}`);
      },
    );
  }

  if (on("list_notes")) {
    server.registerTool(
      "list_notes",
      {
        title: "List notes by type or tag",
        description: "List note titles, filtered by frontmatter type (for example incident, project, person) and/or by tag.",
        inputSchema: {
          type: z.string().optional().describe("Frontmatter type to keep"),
          tag: z.string().optional().describe("Tag to keep, without #"),
          limit: z.number().int().min(1).max(200).default(50),
        },
        annotations: READ_ONLY,
      },
      async ({ type, tag, limit }) => {
        const kept = [...vault.notes.values()].filter(
          (n) => (!type || n.type === type) && (!tag || n.tags.includes(tag.replace(/^#/, ""))),
        );
        const lines = kept.slice(0, limit).map((n) => `- [${n.title}] (${n.type})`);
        return text(`${kept.length} notes match${kept.length > limit ? `, first ${limit} shown` : ""}:\n${lines.join("\n")}`);
      },
    );
  }

  if (on("query_frontmatter")) {
    server.registerTool(
      "query_frontmatter",
      {
        title: "Query frontmatter",
        description:
          "Filter notes by their frontmatter fields and return chosen fields, like a small database query. Link values compare by the linked title. Dates are YYYY-MM-DD and compare in order. Call vault_overview first to see which fields each note type has.",
        inputSchema: {
          type: z.string().optional().describe("Frontmatter type to keep"),
          where: z
            .array(z.object({ field: z.string(), op: z.enum(OPS), value: z.string() }))
            .default([])
            .describe("Conditions, all of which must hold"),
          select: z.array(z.string()).default([]).describe("Fields to return; empty returns all"),
          sort_by: z.string().optional(),
          descending: z.boolean().default(false),
          limit: z.number().int().min(1).max(200).default(50),
        },
        annotations: READ_ONLY,
      },
      async ({ type, where, select, sort_by, descending, limit }) => {
        let kept: Note[] = [...vault.notes.values()].filter(
          (n) => (!type || n.type === type) && where.every((w) => compare(n.frontmatter[w.field], w.op, w.value)),
        );
        if (sort_by) {
          kept = kept.sort((a, b) => plain(a.frontmatter[sort_by]).localeCompare(plain(b.frontmatter[sort_by]), undefined, { numeric: true }));
          if (descending) kept.reverse();
        }
        const lines = kept.slice(0, limit).map((n) => {
          const fields = select.length ? select : Object.keys(n.frontmatter).filter((k) => k !== "tags");
          return `- [${n.title}] ${fields.map((f) => `${f}: ${plain(n.frontmatter[f])}`).join(" | ")}`;
        });
        return text(`${kept.length} notes match${kept.length > limit ? `, first ${limit} shown` : ""}:\n${lines.join("\n")}`);
      },
    );
  }

  if (on("vault_overview")) {
    server.registerTool(
      "vault_overview",
      {
        title: "Vault overview",
        description: "Summarise the vault: how many notes of each type there are and which frontmatter fields each type carries.",
        inputSchema: {},
        annotations: READ_ONLY,
      },
      async () => {
        const types = new Map<string, { count: number; fields: Set<string> }>();
        for (const note of vault.notes.values()) {
          const entry = types.get(note.type) ?? { count: 0, fields: new Set<string>() };
          entry.count += 1;
          for (const key of Object.keys(note.frontmatter)) entry.fields.add(key);
          types.set(note.type, entry);
        }
        const lines = [...types.entries()]
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([type, e]) => `- ${type || "(no type)"}: ${e.count} notes; fields: ${[...e.fields].join(", ")}`);
        return text(`${vault.notes.size} notes.\n${lines.join("\n")}`);
      },
    );
  }
}

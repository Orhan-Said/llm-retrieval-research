// Reads an Obsidian-style vault from disk: Markdown files with YAML frontmatter
// and [[wiki-links]]. Everything is derived from the files, as Obsidian does;
// nothing is written back. Search is BM25 over paragraph chunks in an in-memory
// SQLite FTS5 table (Node's built-in SQLite, so there is no native module to build).

import { readdirSync, readFileSync, statSync } from "node:fs";
import { basename, join, relative } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { parse as parseYaml } from "yaml";

export type Frontmatter = Record<string, unknown>;

export interface Note {
  title: string;
  path: string;
  text: string;
  frontmatter: Frontmatter;
  type: string;
  tags: string[];
  links: { target: string; label?: string }[];
}

export interface Backlink {
  source: string;
  line: string;
}

export interface Hit {
  title: string;
  text: string;
  score: number;
}

const FRONT = /^---\n([\s\S]*?)\n---\n/;
const WIKILINK = /\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]/g;
const WORD = /[A-Za-z0-9]+/g;
const CHUNK_CHARS = 1000;

/** `[[Team X]]` and `[[Team X|the team]]` both become `Team X`. */
export function unlink(value: unknown): string {
  return String(value ?? "").replace(WIKILINK, (_all, target: string) => target.trim());
}

function markdownFiles(dir: string): string[] {
  const found: string[] = [];
  for (const name of readdirSync(dir).sort()) {
    if (name.startsWith(".")) continue;
    const full = join(dir, name);
    if (statSync(full).isDirectory()) found.push(...markdownFiles(full));
    else if (name.endsWith(".md")) found.push(full);
  }
  return found;
}

function parseNote(file: string, root: string): Note {
  const text = readFileSync(file, "utf8");
  const front = FRONT.exec(text);
  const parsed: unknown = front ? parseYaml(front[1] ?? "") : {};
  const frontmatter = (parsed && typeof parsed === "object" ? parsed : {}) as Frontmatter;
  const links: Note["links"] = [];
  for (const match of text.matchAll(WIKILINK)) {
    const target = (match[1] ?? "").trim();
    if (!links.some((l) => l.target === target)) {
      links.push({ target, ...(match[2] ? { label: match[2].trim() } : {}) });
    }
  }
  const tags = Array.isArray(frontmatter.tags) ? frontmatter.tags.map(String) : [];
  return {
    title: basename(file, ".md"),
    path: relative(root, file),
    text,
    frontmatter,
    type: String(frontmatter.type ?? ""),
    tags,
    links,
  };
}

/** Paragraphs merged up to about CHUNK_CHARS; the frontmatter stays in the first chunk. */
export function chunk(text: string): string[] {
  const chunks: string[] = [];
  let current = "";
  for (const paragraph of text.split(/\n{2,}/)) {
    if (current && current.length + paragraph.length > CHUNK_CHARS) {
      chunks.push(current);
      current = "";
    }
    current = current ? `${current}\n\n${paragraph}` : paragraph;
  }
  if (current.trim()) chunks.push(current);
  return chunks;
}

export class Vault {
  readonly notes = new Map<string, Note>();
  readonly backlinks = new Map<string, Backlink[]>();
  private readonly db = new DatabaseSync(":memory:");
  private readonly chunkOwner: string[] = [];
  readonly root: string;

  constructor(root: string) {
    this.root = root;
    for (const file of markdownFiles(root)) {
      const note = parseNote(file, root);
      this.notes.set(note.title, note);
    }
    this.db.exec("CREATE VIRTUAL TABLE chunks USING fts5(title, body, tokenize='porter unicode61')");
    const insert = this.db.prepare("INSERT INTO chunks(rowid, title, body) VALUES (?, ?, ?)");
    this.db.exec("BEGIN");
    for (const note of this.notes.values()) {
      note.links = note.links.filter((l) => this.notes.has(l.target) && l.target !== note.title);
      for (const link of note.links) {
        const line = note.text.split("\n").find((l) => l.includes(`[[${link.target}`)) ?? "";
        const list = this.backlinks.get(link.target) ?? [];
        list.push({ source: note.title, line: line.trim() });
        this.backlinks.set(link.target, list);
      }
      for (const piece of chunk(note.text)) {
        this.chunkOwner.push(note.title);
        insert.run(this.chunkOwner.length, note.title, piece);
      }
    }
    this.db.exec("COMMIT");
  }

  /** BM25 over chunks. The query's words are joined with OR, each quoted, so no
   * FTS5 syntax from the caller is ever interpreted. */
  search(query: string, limit: number): Hit[] {
    const words = [...new Set((query.match(WORD) ?? []).map((w) => w.toLowerCase()))];
    if (words.length === 0) return [];
    const match = words.map((w) => `"${w}"`).join(" OR ");
    const rows = this.db
      .prepare("SELECT title, body, bm25(chunks) AS score FROM chunks WHERE chunks MATCH ? ORDER BY score, rowid LIMIT ?")
      .all(match, limit) as { title: string; body: string; score: number }[];
    return rows.map((r) => ({ title: r.title, text: r.body, score: -r.score }));
  }

  /** Titles that contain the text, for "did you mean" on a missed lookup. */
  suggest(title: string, limit = 5): string[] {
    const needle = title.toLowerCase();
    const close = [...this.notes.keys()].filter((t) => t.toLowerCase().includes(needle));
    if (close.length > 0) return close.slice(0, limit);
    return [...new Set(this.search(title, limit * 2).map((h) => h.title))].slice(0, limit);
  }

  get chunkCount(): number {
    return this.chunkOwner.length;
  }
}

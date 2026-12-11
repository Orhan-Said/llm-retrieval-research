"""Structured retrieval: frontmatter and links in SQLite, queried with SQL the model writes.

This is what a Dataview-style layer over a vault offers. It can only answer what
the frontmatter and the link graph record; facts that live in the prose of a
note are out of its reach, and the arm then answers NOT_FOUND.
"""

from __future__ import annotations

import re
import sqlite3
import time

from lrr.arms.base import Bench, Outcome
from lrr.llm import ask
from lrr.prompts import SQL_ANSWER, SQL_WRITE
from lrr.vault.parse import WIKILINK, Vault

MAX_ROWS = 50
MAX_STEPS = 2_000_000  # SQLite virtual-machine steps before a query is aborted
# The rendered result that may enter the answer prompt. Fifty rows of the widest
# honest result (a few titles and dates) fit easily; 8000 characters is about 2,200
# o200k tokens at the 3.7 characters a token measured on vault-S, close to the
# five 256-token chunks a retrieving arm shows. Without it, one group_concat over
# the link table becomes the whole prompt.
MAX_RESULT_CHARS = 8000
# The largest string or blob one value may hold (SQLITE_LIMIT_LENGTH; SQLite's
# default is about a billion bytes). zeroblob, randomblob, printf and group_concat
# can each build one value that large in a single step, which the progress handler
# cannot interrupt. The whole of vault-S is about 240,000 characters, so no query
# over these tables needs more than this.
MAX_VALUE_BYTES = 1_000_000
FENCED = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
READ_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE}


def unlink(value: object) -> object:
    if isinstance(value, str):
        return WIKILINK.sub(lambda m: m.group(1).strip(), value)
    return value


def build_db(vault: Vault) -> sqlite3.Connection:
    """One table per note type, columns taken from that type's frontmatter keys."""
    db = sqlite3.connect(":memory:", check_same_thread=False)
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
    by_type: dict[str, list] = {}
    for note in vault.notes.values():
        by_type.setdefault(note.type or "untyped", []).append(note)
    for kind, notes in sorted(by_type.items()):
        fields = list(dict.fromkeys(k for n in notes for k in n.frontmatter
                                    if k not in ("type", "tags")))
        columns = ", ".join(f'"{f}"' for f in ["title", *fields])
        db.execute(f'CREATE TABLE "{kind}" ({columns})')
        marks = ", ".join("?" for _ in range(len(fields) + 1))
        db.executemany(
            f'INSERT INTO "{kind}" VALUES ({marks})',
            [[n.title, *[_cell(n.frontmatter.get(f)) for f in fields]] for n in notes])
    db.execute("CREATE TABLE links (source, target)")
    db.executemany("INSERT INTO links VALUES (?, ?)",
                   [(n.title, t) for n in vault.notes.values() for t in n.links])
    db.execute("CREATE TABLE tags (title, tag)")
    db.executemany("INSERT INTO tags VALUES (?, ?)",
                   [(n.title, t) for n in vault.notes.values() for t in n.tags])
    db.commit()
    return db


def _cell(value: object) -> object:
    if isinstance(value, list):
        return "; ".join(str(unlink(v)) for v in value)
    value = unlink(value)
    return value if isinstance(value, (int, float, str)) or value is None else str(value)


def schema(db: sqlite3.Connection) -> str:
    """Each table's CREATE statement and two of its rows, as the model sees it."""
    parts = []
    tables = db.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name")
    for name, ddl in tables.fetchall():
        rows = db.execute(f'SELECT * FROM "{name}" LIMIT 2').fetchall()
        parts.append(f"{ddl};\n-- e.g. " + " | ".join(str(r) for r in rows))
    return "\n\n".join(parts)


def run_query(db: sqlite3.Connection, statement: str) -> tuple[list[str], list[tuple]]:
    """Run one statement that may only read. Anything else raises."""
    steps = {"n": 0}

    def tick() -> int:
        steps["n"] += 1000
        return int(steps["n"] > MAX_STEPS)

    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in READ_ACTIONS
                      else sqlite3.SQLITE_DENY)
    db.set_progress_handler(tick, 1000)
    try:
        cursor = db.execute(statement)
        rows = cursor.fetchmany(MAX_ROWS)
        return [d[0] for d in cursor.description or []], rows
    finally:
        db.set_authorizer(None)
        db.set_progress_handler(None, 0)


def render_lines(columns: list[str], rows: list[tuple]) -> list[str]:
    """The header, then one entry per row. An entry may hold newlines of its own
    when a value does, so entries, not lines of text, are what count as rows."""
    return [" | ".join(columns), *[" | ".join(str(v) for v in row) for row in rows]]


def render(columns: list[str], rows: list[tuple]) -> str:
    return "\n".join(render_lines(columns, rows)) if rows else "(no rows)"


def cut(table: str, lines: list[str], limit: int) -> tuple[str, int]:
    """The table as the model may see it, and how many of its rows survive whole.
    Rows past the cut were never shown, so their titles must not count as found.
    A row counts once it and the newline after it fit, measured on the rendered
    rows: counting newlines in the cut text would count a multi-line value as
    several rows and credit rows the model never saw."""
    if len(table) <= limit:
        return table, len(lines) - 1
    used, whole = len(lines[0]) + 1, 0
    for line in lines[1:]:
        used += len(line) + 1
        if used > limit:
            break
        whole += 1
    return table[:limit], whole


def describe(statement: str, lines: list[str], table: str, limit: int) -> tuple[str, int]:
    """The context for the answer call, saying so when the table was cut."""
    shown, whole = cut(table, lines, limit)
    rows = len(lines) - 1
    size = f", cut to the first {limit} of {len(table)} characters" if len(table) > limit else ""
    return f"SQL:\n{statement}\n\nResult ({rows} rows{size}):\n{shown}", whole


def make_text2sql(vault: Vault):
    db = build_db(vault)
    system = SQL_WRITE.format(schema=schema(db))

    async def text2sql(bench: Bench, q: dict) -> Outcome:
        calls = []
        messages: list = [("system", system), ("human", q["question"])]
        statement, table, error = "", "", ""
        columns: list[str] = []
        rows: list[tuple] = []
        seconds = 0.0
        for attempt in range(2):  # one retry, with the database's error message
            reply, call = await ask(messages, "sql")
            calls.append(call)
            found = FENCED.search(reply)
            if "NO_QUERY" in reply and not found:  # the model's own decision, not a failure
                return Outcome("The database cannot answer this.\nANSWER: NOT_FOUND",
                               calls=calls, trace={"sql": None, "attempts": attempt + 1,
                                                   "query_failed": False})
            statement = (found.group(1) if found else reply).strip().rstrip(";")
            start = time.perf_counter()
            try:
                columns, rows = run_query(db, statement)
                error = ""
            except sqlite3.Error as failure:
                error = f"{type(failure).__name__}: {failure}"
            seconds += time.perf_counter() - start
            if not error:
                break
            messages += [("ai", reply), ("human", f"SQLite rejected that: {error}. "
                                                  "Reply with a corrected statement.")]
        if error:
            # NOT_FOUND here is not an abstention: the summary must not count it as
            # a correct decline on an unanswerable question.
            return Outcome(f"The query failed: {error}\nANSWER: NOT_FOUND", calls=calls,
                           retrieval_s=seconds, trace={"sql": statement, "error": error,
                                                       "attempts": 2, "query_failed": True})
        table = render(columns, rows)
        context, whole = describe(statement, render_lines(columns, rows), table,
                                  MAX_RESULT_CHARS)
        reply, call = await ask([("system", SQL_ANSWER),
                                 ("human", f"{context}\n\nQuestion: {q['question']}")], "answer")
        titles = list(dict.fromkeys(str(v) for row in rows[:whole] for v in row
                                    if str(v) in bench.index.docs))
        return Outcome(reply, [context], titles, [*calls, call], seconds,
                       {"sql": statement, "rows": len(rows), "result_chars": len(table),
                        "query_failed": False})

    return text2sql

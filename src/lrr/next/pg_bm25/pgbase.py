"""What every new Postgres store of the follow-up shares: one table per store named
after it, a BM25 index of one of the two extensions, plan recording per search
setting, and what each extension reports about its index.

Statements run with `prepare=False` on a connection that never prepares, so each query
is planned afresh under the setting in force (see `pg.py`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import LiteralString

import psycopg
from psycopg import sql

from lrr.bench.steps import StoreSteps
from lrr.bench.stores_server import plan_nodes
from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.inputs import Inputs
from lrr.next.pg_bm25.pg import Server, connect, facts
from lrr.next.pg_bm25.settings import (
    SETTLE_LIMIT,
    SETTLE_QUIET,
    SETTLE_STEP,
    TEXTSEARCH_CONFIG,
    Query,
    Ranking,
)

Params = dict[str, object] | tuple[object, ...]
SIGNED = re.compile(r"'-\d")  # a lexeme like '-1083': the parser's signed integer


def settle_until_quiet(read: Callable[[], object], quiet_s: float, limit_s: float,
                       step_s: float, clock: Callable[[], float] = time.monotonic,
                       sleep: Callable[[float], None] = time.sleep) -> float:
    """Read `read()` every `step_s` until it has not changed for `quiet_s`, or until
    `limit_s` has passed. Returns the seconds waited; a caller compares it with the
    limit to tell a quiet index from a timed-out wait."""
    start = clock()
    last, changed_at = read(), 0.0
    while True:
        elapsed = clock() - start
        if elapsed - changed_at >= quiet_s or elapsed >= limit_s:
            return elapsed
        sleep(step_s)
        now = read()
        if now != last:
            last, changed_at = now, clock() - start


def drop_zero(rows: list[tuple]) -> tuple[tuple[tuple[int, float], ...], int]:
    """pg_textsearch's sequential plan returns non-matching rows with score 0; the index
    plan returns matching rows only. Zero rows are dropped and counted."""
    kept = tuple((int(r[0]), float(r[1])) for r in rows if float(r[1]) != 0.0)
    return kept, len(rows) - len(kept)


class PgStore(StoreSteps):
    """A store on one of the two servers. Subclasses give `statement` and `build`."""

    drops_zero = False

    def __init__(self, name: str, server: Server, variants: tuple[str, ...],
                 vectors: bool = False) -> None:
        self.name = name
        self.server: Server = server
        self.variants = variants
        self.table = q.table_name(name)
        self.index = q.index_name(self.table, "bm25")
        self.db = connect(server, vectors=vectors)
        self.plans: dict[str, list[str]] = {}
        self.current = ""
        self.signed: int | None = None

    @staticmethod
    def kind(variant: str) -> str:
        """The query input a variant sends: its name up to the first hyphen
        ('question-ef40' sends the question)."""
        return variant.split("-")[0] if variant.startswith(("question", "terms")) else variant

    def statement(self, query: Query, k: int, variant: str) -> tuple[sql.Composed, Params]:
        raise NotImplementedError

    def apply(self, variant: str) -> None:
        """Switch the session to a variant's setting; most variants have none."""
        self.current = variant

    def execute(self, statement: sql.Composed, params: Params | None = None) -> list[tuple]:
        return self.db.execute(statement, params, prepare=False).fetchall()

    def rank(self, query: Query, k: int, variant: str) -> Ranking:
        if variant != self.current:
            self.apply(variant)
        statement, params = self.statement(query, k, variant)
        if _empty(params):
            return Ranking(())
        rows = self.execute(statement, params)
        if self.drops_zero:
            hits, dropped = drop_zero(rows)
            return Ranking(hits, dropped)
        return Ranking(tuple((int(r[0]), float(r[1])) for r in rows))

    def search(self, query: Query, k: int, variant: str) -> list[int]:
        return self.rank(query, k, variant).ids

    def use_variant(self, variant: str, probe: Query, k: int) -> None:
        """Apply the setting, then record the plan of the timed statement under it."""
        self.apply(variant)
        statement, params = self.statement(probe, k, variant)
        plan = self.execute(sql.SQL("EXPLAIN ") + statement, params)
        self.plans = {**self.plans, variant: plan_nodes([str(r[0]) for r in plan])}

    def drop(self) -> None:
        self.db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(self.table)))
        self.plans, self.current, self.signed = {}, "", None

    def floor(self) -> None:
        self.db.execute("SELECT 1").fetchall()

    def size_bytes(self) -> dict[str, int]:
        row = self.db.execute("SELECT pg_total_relation_size(to_regclass(%s))",
                              (self.table,)).fetchone()
        size = int(row[0]) if row and row[0] is not None else 0
        return {"allocated": size, "apparent": size}

    def relation_bytes(self, name: str) -> int:
        row = self.db.execute("SELECT pg_relation_size(to_regclass(%s))", (name,)).fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def base_info(self) -> dict:
        options = self.db.execute("SELECT reloptions FROM pg_class WHERE oid = "
                                  "to_regclass(%s)", (self.table,)).fetchone()
        return {"plans": dict(self.plans), **facts(self.db, self.server),
                "index_bytes": self.relation_bytes(self.index),
                "table_options": list(options[0] or []) if options else [],
                "size_scope": ("table, its indexes and TOAST (pg_total_relation_size), "
                               "without WAL")}

    # Building blocks of `build`.
    def create_table(self, inputs: Inputs, form: str, vectors: bool = False) -> None:
        columns = sql.SQL("(id int PRIMARY KEY, body text NOT NULL{})").format(
            sql.SQL(", embedding vector({})").format(sql.Literal(inputs.vectors.shape[1]))
            if vectors else sql.SQL(""))
        t = sql.Identifier(self.table)
        self.db.execute(sql.SQL("CREATE TABLE {} ").format(t) + columns)
        bodies = inputs.body(form)
        if vectors:
            copy_in = sql.SQL("COPY {} (id, body, embedding) FROM STDIN WITH (FORMAT BINARY)")
            with self.db.cursor() as cur, cur.copy(copy_in.format(t)) as copy:
                copy.set_types(["int4", "text", "vector"])
                for i, (body, vector) in enumerate(zip(bodies, inputs.vectors, strict=True)):
                    copy.write_row((i, body, vector))
            return
        with self.db.cursor() as cur, cur.copy(
                sql.SQL("COPY {} (id, body) FROM STDIN").format(t)) as copy:
            for i, body in enumerate(bodies):
                copy.write_row((i, body))

    def analyze(self) -> None:
        self.db.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(self.table)))


def _empty(params: Params) -> bool:
    """A query that sends no words (every token a stop word) finds nothing."""
    values = params.values() if isinstance(params, dict) else params
    return any(isinstance(v, str) and not v.strip() for v in values)


# pg_textsearch
NOSTOP_EXISTS = ("SELECT count(*) FROM pg_ts_config c JOIN pg_namespace n "
                 "ON n.oid = c.cfgnamespace WHERE n.nspname || '.' || c.cfgname = %s")


def nostop_exists(db: psycopg.Connection) -> bool:
    row = db.execute(NOSTOP_EXISTS, (TEXTSEARCH_CONFIG,)).fetchone()
    return bool(row and row[0])


def ensure_nostop(db: psycopg.Connection) -> None:
    """Create the no-stop configuration once per server; an index names it by text."""
    if not nostop_exists(db):
        for statement in q.nostop_config():
            db.execute(statement)


def textsearch_index(db: psycopg.Connection, table: str, index: str, config: str,
                     k1: float, b: float) -> None:
    if config == TEXTSEARCH_CONFIG:
        ensure_nostop(db)
    db.execute(sql.SQL("CREATE INDEX {} ON {} USING bm25 (body) WITH (text_config = {}, "
                       "k1 = {}, b = {})").format(
        sql.Identifier(index), sql.Identifier(table), sql.Literal(config), sql.Literal(k1),
        sql.Literal(b)))


ON_DISK = re.compile(r"on-disk:\s*(\d+)\s*bytes")


def textsearch_state(db: psycopg.Connection, index: str) -> dict:
    """What `bm25_summarize_index` prints, and the on-disk bytes it names."""
    row = db.execute("SELECT bm25_summarize_index(%s)", (index,)).fetchone()
    text = str(row[0]) if row else ""
    found = ON_DISK.search(text)
    return {"bm25_summarize_index": text, "live_bytes": int(found.group(1)) if found else None}


def signed_chunks(db: psycopg.Connection, source: sql.Composable,
                  vector: sql.Composable) -> int:
    """Chunks whose tsvector holds a signed-number lexeme ('-1083')."""
    row = db.execute(sql.SQL("SELECT count(*) FROM {} WHERE {}::text ~ %s").format(
        source, vector), (SIGNED.pattern,)).fetchone()
    return int(row[0]) if row else 0


# ParadeDB
def paradedb_index(db: psycopg.Connection, table: str, index: str,
                   tokenizer: LiteralString) -> list[str]:
    """CREATE INDEX over (id, body cast to the tokenizer). Returns the server's notices
    (it sets vacuum_index_cleanup = on on the table)."""
    notices: list[str] = []

    def keep(diagnostic: psycopg.errors.Diagnostic) -> None:
        notices.append(str(diagnostic.message_primary))

    db.add_notice_handler(keep)
    try:
        db.execute(sql.SQL("CREATE INDEX {} ON {} USING bm25 (id, (body::{}))").format(
            sql.Identifier(index), sql.Identifier(table), sql.SQL(tokenizer)))
    finally:
        db.remove_notice_handler(keep)
    return notices


def paradedb_state(db: psycopg.Connection, index: str) -> tuple[int, int]:
    """Visible segments and their live bytes (paradedb.index_info)."""
    row = db.execute("SELECT count(*), coalesce(sum(byte_size), 0) FROM paradedb.index_info(%s) "
                     "WHERE visible", (index,)).fetchone()
    return (int(row[0]), int(row[1])) if row else (0, 0)


def paradedb_settle(db: psycopg.Connection, index: str) -> dict[str, float]:
    """Wait until segment count and live bytes stay unchanged."""
    waited = settle_until_quiet(lambda: paradedb_state(db, index), SETTLE_QUIET, SETTLE_LIMIT,
                                SETTLE_STEP)
    return {"settle_wait_s": round(waited, 1), "settle_quiet": float(waited < SETTLE_LIMIT)}


def paradedb_info(db: psycopg.Connection, index: str) -> dict:
    segments, live = paradedb_state(db, index)
    listed = db.execute("SELECT segment_idx, num_docs, num_deleted FROM "
                        "pdb.index_segments(%s) ORDER BY segment_idx", (index,)).fetchall()
    return {"segments": segments, "live_bytes": live,
            "index_segments": [[int(v) for v in r] for r in listed]}

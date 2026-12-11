"""The keyword stores: the two published ones re-run at this code, and the two BM25
extensions.

`SqliteRerun` and `FtsRerun` subclass the published `SqliteFts` and `PostgresFts`, so
their published variants send the published statements. `FtsRerun` never calls
`PostgresFts.__init__`, which connects to the published server on 55432; it opens the
textsearch server instead, with the published `lexical` names inside schema `pgbm25`,
and adds two variants that let the server parse the question (`_q`).
"""

from __future__ import annotations

import time
from typing import LiteralString

from psycopg import sql

from lrr.bench.lexical import PostgresFts, SqliteFts
from lrr.next.pg_bm25 import pgbase
from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.inputs import Inputs, sent
from lrr.next.pg_bm25.pg import connect, facts
from lrr.next.pg_bm25.pgbase import PgStore, settle_until_quiet
from lrr.next.pg_bm25.settings import SCHEMA, SQLITE_VERSION, Query, Ranking

__all__ = ["FtsRerun", "ParadedbStore", "SqliteRerun", "TextsearchStore", "settle_until_quiet"]

FTS5_RANK = ("SELECT rowid, bm25(chunks) FROM chunks WHERE chunks MATCH ? "
             "ORDER BY bm25(chunks), rowid LIMIT ?")


class SqliteRerun(SqliteFts):
    """The published FTS5 store; `rank` adds FTS5's score (negative, best first) to the
    published statement's order. `root` holds the database file."""

    def build(self, inputs: Inputs) -> dict[str, float]:  # type: ignore[override]
        return super().build(inputs.as_bench())

    def rank(self, query: Query, k: int, variant: str) -> Ranking:
        assert self.db is not None, "build first"
        if not query.terms:
            return Ranking(())
        rows = self.db.execute(FTS5_RANK, (" OR ".join(f'"{w}"' for w in query.terms),
                                           k)).fetchall()
        return Ranking(tuple((int(r[0]) - 1, float(r[1])) for r in rows))

    def search(self, query: Query, k: int, variant: str) -> list[int]:  # type: ignore[override]
        return super().search(query.text, k, variant)

    def info(self) -> dict:
        return {**super().info(), "sqlite_version": SQLITE_VERSION}


class FtsRerun(PostgresFts):
    variants = ("ts_rank", "ts_rank_cd", "ts_rank_q", "ts_rank_cd_q")
    PUBLISHED = ("ts_rank", "ts_rank_cd")

    def __init__(self) -> None:  # no super().__init__(): it connects to port 55432
        self.db = connect("textsearch", options=f"-c search_path={SCHEMA},public")
        self.db.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.SQL(SCHEMA)))
        self.table = sql.Identifier(SCHEMA, "lexical")
        self.plans: dict[str, list[str]] = {}
        self.signed: int | None = None

    def build(self, inputs: Inputs) -> dict[str, float]:  # type: ignore[override]
        self.plans, self.signed = {}, None
        return super().build(inputs.as_bench())

    def statement(self, query: Query, k: int, variant: str) -> tuple[sql.Composed, tuple]:
        cd = variant.startswith("ts_rank_cd")
        if variant in self.PUBLISHED:
            return q.ts_rank_terms(self.table, k, cd), (" | ".join(query.terms),)
        return q.ts_rank_question(self.table, k, cd), (query.text,)

    def rank(self, query: Query, k: int, variant: str) -> Ranking:
        if variant in self.PUBLISHED and not query.terms:
            return Ranking(())
        statement, params = self.statement(query, k, variant)
        rows = self.db.execute(statement, params, prepare=False).fetchall()
        return Ranking(tuple((int(r[0]), float(r[1])) for r in rows))

    def search(self, query: Query, k: int, variant: str) -> list[int]:  # type: ignore[override]
        if variant in self.PUBLISHED:
            return super().search(query.text, k, variant)
        return self.rank(query, k, variant).ids

    def use_variant(self, variant: str, probe: Query, k: int) -> None:
        statement, params = self.statement(probe, k, variant)
        plan = self.db.execute(sql.SQL("EXPLAIN ") + statement, params, prepare=False)
        self.plans = {**self.plans, variant: [str(r[0]) for r in plan.fetchall()][:8]}

    def info(self) -> dict:
        if self.signed is None:
            self.signed = pgbase.signed_chunks(self.db, self.table, sql.SQL("tsv"))
        published = super().info()
        # The published store names its GIN index size gin_index_bytes; the timing table
        # reads every store's index size from index_bytes.
        return {**published, "index_bytes": published["gin_index_bytes"],
                "plans": dict(self.plans), **facts(self.db, "textsearch"),
                "signed_number_chunks": self.signed}


class TextsearchStore(PgStore):
    """pg_textsearch: a bm25 index over `body` with a text search configuration."""

    drops_zero = True

    def __init__(self, name: str, config: str, form: str, k1: float, b: float,
                 inputs: tuple[str, ...]) -> None:
        super().__init__(name, "textsearch", inputs)
        self.config, self.form, self.k1, self.b = config, form, k1, b

    def statement(self, query: Query, k: int, variant: str) -> tuple[sql.Composed, dict]:
        return q.textsearch_rank(self.table, self.index, k), {"q": sent(query, self.kind(variant))}

    def build(self, inputs: Inputs) -> dict[str, float]:
        start = time.perf_counter()
        self.create_table(inputs, self.form)
        loaded = time.perf_counter()
        pgbase.textsearch_index(self.db, self.table, self.index, self.config, self.k1, self.b)
        self.analyze()
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def full_scan(self, query: Query, k: int, variant: str) -> Ranking:
        """The same statement with index scans off: every row scored on the sequential
        path, in float8, for `topk_exact`."""
        self.db.execute("SET enable_indexscan = off")
        try:
            return self.rank(query, k, variant)
        finally:
            self.db.execute("RESET enable_indexscan")

    def info(self) -> dict:
        if self.signed is None:
            vector = sql.SQL("to_tsvector({}::regconfig, body)").format(sql.Literal(self.config))
            self.signed = pgbase.signed_chunks(self.db, sql.Identifier(self.table), vector)
        return {**self.base_info(), **pgbase.textsearch_state(self.db, self.index),
                "index": f"bm25 (body), text_config {self.config}, k1 {self.k1}, b {self.b}",
                "form": self.form, "signed_number_chunks": self.signed}


class ParadedbStore(PgStore):
    """ParadeDB pg_search: a bm25 index over (id, body cast to a tokenizer)."""

    def __init__(self, name: str, tokenizer: LiteralString, form: str,
                 inputs: tuple[str, ...]) -> None:
        super().__init__(name, "paradedb", inputs)
        self.tokenizer: LiteralString = tokenizer
        self.form = form
        self.notices: list[str] = []

    def statement(self, query: Query, k: int, variant: str) -> tuple[sql.Composed, dict]:
        return q.paradedb_rank(self.table, k), {"q": sent(query, self.kind(variant))}

    def build(self, inputs: Inputs) -> dict[str, float]:
        start = time.perf_counter()
        self.create_table(inputs, self.form)
        loaded = time.perf_counter()
        self.notices = pgbase.paradedb_index(self.db, self.table, self.index, self.tokenizer)
        self.analyze()
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def settle(self) -> dict[str, float]:
        return pgbase.paradedb_settle(self.db, self.index)

    def info(self) -> dict:
        return {**self.base_info(), **pgbase.paradedb_info(self.db, self.index),
                "index": f"bm25 (id, body::{self.tokenizer})", "form": self.form,
                "notices": list(self.notices)}

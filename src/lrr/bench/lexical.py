"""Keyword search over the same chunks in SQLite FTS5 and in Postgres full-text search.

Both get the query the retrieval methods use: the question's words joined with OR.
FTS5 ranks with BM25. Postgres has no BM25 built in; its `ts_rank` and
`ts_rank_cd` use term frequency and proximity but no corpus statistics.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import ClassVar

import psycopg
from psycopg import sql

from lrr.bench.data import POSTGRES, BenchData
from lrr.bench.steps import StoreSteps
from lrr.bench.stores_local import tree_bytes
from lrr.retrieval.index import query_terms


def terms(query: str) -> list[str]:
    """The same split as the retrieval index, so both keyword stores are asked with
    the words the methods use. On the vault's questions it equals an ASCII split."""
    return query_terms(query)


class SqliteFts(StoreSteps):
    name = "sqlite-fts5"
    variants = ("bm25",)

    def __init__(self, root: Path) -> None:
        self.path = root / "sqlite-fts5" / "chunks.db"
        self.db: sqlite3.Connection | None = None

    def drop(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        self.path.unlink(missing_ok=True)

    def build(self, data: BenchData) -> dict[str, float]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        start = time.perf_counter()
        db.execute("CREATE VIRTUAL TABLE chunks USING fts5(text, tokenize='porter unicode61')")
        db.executemany("INSERT INTO chunks(rowid, text) VALUES (?, ?)",
                       ((i + 1, text) for i, text in enumerate(data.texts)))
        db.commit()
        loaded = time.perf_counter()
        db.execute("INSERT INTO chunks(chunks) VALUES ('optimize')")
        db.commit()
        self.db = db
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def search(self, query: str, k: int, variant: str) -> list[int]:
        assert self.db is not None
        words = terms(query)
        if not words:
            return []
        rows = self.db.execute(
            "SELECT rowid FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks), rowid LIMIT ?",
            (" OR ".join(f'"{w}"' for w in words), k)).fetchall()
        return [int(r[0]) - 1 for r in rows]

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path)

    def info(self) -> dict:
        return {"index": "fts5, porter unicode61, optimized",
                "size_scope": "the SQLite database file"}


class PostgresFts(StoreSteps):
    name = "postgres-fts"
    variants = ("ts_rank", "ts_rank_cd")
    RANK: ClassVar[dict[str, sql.SQL]] = {"ts_rank": sql.SQL("ts_rank"),
                                           "ts_rank_cd": sql.SQL("ts_rank_cd")}

    def __init__(self) -> None:
        self.db = psycopg.connect(POSTGRES, autocommit=True)
        self.table = sql.Identifier("lexical")

    def query(self, variant: str, k: int) -> sql.Composed:
        return sql.SQL("SELECT id FROM {t}, to_tsquery('english', %s) q WHERE tsv @@ q "
                       "ORDER BY {f}(tsv, q, 1) DESC, id LIMIT {k}").format(
            t=self.table, f=self.RANK[variant], k=sql.Literal(k))

    def drop(self) -> None:
        self.db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self.table))

    def build(self, data: BenchData) -> dict[str, float]:
        start = time.perf_counter()
        self.db.execute(sql.SQL(
            "CREATE TABLE {} (id int PRIMARY KEY, body text NOT NULL, tsv tsvector "
            "GENERATED ALWAYS AS (to_tsvector('english', body)) STORED)").format(self.table))
        copy_in = sql.SQL("COPY {} (id, body) FROM STDIN").format(self.table)
        with self.db.cursor() as cur, cur.copy(copy_in) as copy:
            for i, text in enumerate(data.texts):
                copy.write_row((i, text))
        loaded = time.perf_counter()
        self.db.execute(sql.SQL("CREATE INDEX lexical_gin ON {} USING gin (tsv)")
                        .format(self.table))
        self.db.execute(sql.SQL("ANALYZE {}").format(self.table))
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def search(self, query: str, k: int, variant: str) -> list[int]:
        words = terms(query)
        if not words:
            return []
        rows = self.db.execute(self.query(variant, k), (" | ".join(words),)).fetchall()
        return [int(r[0]) for r in rows]

    def floor(self) -> None:
        self.db.execute("SELECT 1").fetchall()

    def size_bytes(self) -> dict[str, int]:
        row = self.db.execute("SELECT pg_total_relation_size('lexical'::regclass)").fetchone()
        size = int(row[0]) if row else 0
        return {"allocated": size, "apparent": size}

    def info(self) -> dict:
        plan = self.db.execute(sql.SQL("EXPLAIN ") + self.query("ts_rank", 30),
                               ("project | owner",)).fetchall()
        size = self.db.execute("SELECT pg_relation_size('lexical_gin'::regclass)").fetchone()
        return {"plan": [r[0].strip()[:90] for r in plan][:6],
                "gin_index_bytes": int(size[0]) if size else 0,
                "size_scope": ("table, its indexes and TOAST (pg_total_relation_size), "
                               "without WAL")}

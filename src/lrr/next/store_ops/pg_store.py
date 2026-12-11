"""Postgres with pgvector and metadata columns: a sequential scan or an HNSW index,
optional B-tree indexes on the filter columns, the iterative-scan settings of
pgvector 1.0, writes, VACUUM and the environment the server reports.

Each table belongs to one instance and is created and dropped by it alone. Filter
values are SQL literals and queries are not prepared, for the reasons
`PgvectorStore` gives: the planner must see the constants, and a cached plan would
survive a SET. Every variant sends its whole set of settings, so no setting of an
earlier variant leaks into the next.
"""

from __future__ import annotations

import time
from typing import LiteralString, cast

import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql

from lrr.next.store_ops.dialects import check_name, sql_where
from lrr.next.store_ops.meta import ChunkMeta
from lrr.next.store_ops.settings import POSTGRES, Filter


def _settings(ef: str = "40", scan: str = "strict_order", tuples: str = "20000",
              forced: bool = False) -> tuple[str, ...]:
    """The statements of one variant. The defaults are the server's own boot values
    (read for the design), so "strict" is pgvector 1.0.0 as installed. `forced` turns
    off the plans that avoid the index, for the diagnostic variants."""
    allowed = "off" if forced else "on"
    return (f"SET hnsw.ef_search = {ef}", f"SET hnsw.iterative_scan = {scan}",
            f"SET hnsw.max_scan_tuples = {tuples}", f"SET enable_seqscan = {allowed}",
            f"SET enable_bitmapscan = {allowed}")


SETTINGS: dict[str, tuple[str, ...]] = {
    "seq": _settings(), "btree": _settings(), "exact": _settings(),
    "strict": _settings(), "strict-btree": _settings(),
    "off": _settings(scan="off"),
    "relaxed": _settings(scan="relaxed_order"),
    "strict-ef200": _settings(ef="200"),
    "strict-ef1000": _settings(ef="1000"),  # widest published setting, concurrency sweep
    "strict-tuples100k": _settings(tuples="100000"),
    "off-forced": _settings(scan="off", forced=True),
    "strict-forced": _settings(forced=True),
}
BTREES = ("division", "type", "year")


def plan_nodes(lines: list[str]) -> list[str]:
    """The plan's nodes, as `lrr.bench.stores_server.plan_nodes` (repeated here so
    worker processes need not import torch)."""
    stripped = [line.strip() for line in lines]
    return [line[:120] for i, line in enumerate(stripped) if i == 0 or line.startswith("->")]


def _array(value: object) -> np.ndarray:
    """pgvector's psycopg loader gives a `Vector` for binary results and an array for
    text ones; both become a float32 array."""
    if isinstance(value, Vector):
        return value.to_numpy().astype(np.float32)
    return np.asarray(value, dtype=np.float32)


class MetaPgvector:
    def __init__(self, table: str, indexed: bool, btree: bool,
                 variants: tuple[str, ...] | None = None) -> None:
        self.obj = check_name(table)
        self.indexed, self.btree = indexed, btree
        self.name = "pgvector-hnsw" if indexed else "pgvector"
        default = ((("strict-btree",) if btree else
                    ("strict", "off", "relaxed", "strict-ef200", "strict-tuples100k",
                     "off-forced", "strict-forced"))
                   if indexed else (("btree",) if btree else ("seq",)))
        self.variants = variants or default
        unknown = [v for v in self.variants if v not in SETTINGS]
        if unknown:
            raise ValueError(f"{table}: unknown variants {unknown}")
        self.table = sql.Identifier(table)
        self.index = sql.Identifier(f"{table}_hnsw")
        self.db = psycopg.connect(POSTGRES, autocommit=True)
        self.db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.db)
        self.current = ""
        self.plans: dict[str, dict] = {}

    def query(self, k: int, f: Filter | None) -> sql.Composed:
        where = sql.SQL(" WHERE ") + sql_where(f) if f is not None else sql.SQL("")
        return sql.SQL("SELECT id FROM {}{} ORDER BY embedding <#> %s LIMIT {}").format(
            self.table, where, sql.Literal(k))

    def fresh(self) -> None:
        """drop() removes the table, so a build starts from nothing."""

    def drop(self) -> None:
        self.db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self.table))

    def build(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> dict[str, float]:
        start = time.perf_counter()
        self.db.execute(sql.SQL(
            "CREATE TABLE {} (id int PRIMARY KEY, embedding vector({}), division int, "
            "type text, severity text, year int)").format(self.table,
                                                          sql.Literal(vectors.shape[1])))
        copy_in = sql.SQL("COPY {} (id, embedding, division, type, severity, year) "
                          "FROM STDIN WITH (FORMAT BINARY)").format(self.table)
        with self.db.cursor() as cur, cur.copy(copy_in) as copy:
            copy.set_types(["int4", "vector", "int4", "text", "text", "int4"])
            for n, i in enumerate(ids):
                copy.write_row((int(i), vectors[n], *meta.row(n).values()))
        loaded = time.perf_counter()
        if self.indexed:
            self.db.execute(sql.SQL("CREATE INDEX {} ON {} USING hnsw (embedding vector_ip_ops)")
                            .format(self.index, self.table))
        indexed = time.perf_counter()
        if self.btree:
            for column in BTREES:
                self.db.execute(sql.SQL("CREATE INDEX {} ON {} ({})").format(
                    sql.Identifier(f"{self.obj}_{column}"), self.table, sql.SQL(column)))
        btrees = time.perf_counter()
        # Outside the timed queries: hint bits and a checkpoint would otherwise fall in
        # the first measured statements.
        self.db.execute(sql.SQL("VACUUM (ANALYZE) {}").format(self.table))
        self.db.execute("CHECKPOINT")
        self.current, self.plans = "", {}
        return {"load_s": loaded - start, "index_s": indexed - loaded,
                "btree_s": btrees - indexed, "vacuum_s": time.perf_counter() - btrees}

    def attach(self) -> None:
        """The table is on the server; the connection is all a reader needs."""

    def _set(self, variant: str) -> None:
        for statement in SETTINGS[variant]:
            # built in this module from constants only, never from data
            self.db.execute(cast(LiteralString, statement))
        self.current = variant

    def _nodes(self, lines: list[str]) -> dict:
        nodes = plan_nodes(lines)
        marker = f"Index Scan using {self.obj}_hnsw"
        return {"nodes": nodes, "uses_hnsw": any(marker in node for node in nodes)}

    def use_variant(self, variant: str, f: Filter | None, probe: np.ndarray, k: int) -> None:
        """Apply the settings, then record the plan of the timed statement with the
        pass's first query."""
        self._set(variant)
        rows = self.db.execute(sql.SQL("EXPLAIN ") + self.query(k, f), (probe,),
                               prepare=False).fetchall()
        key = f"{variant}/{f.name if f else 'none'}"
        self.plans = {**self.plans, key: self._nodes([r[0] for r in rows])}

    def search(self, vector: np.ndarray, k: int, variant: str, f: Filter | None) -> list[int]:
        if variant != self.current:
            self._set(variant)
        rows = self.db.execute(self.query(k, f), (vector,), prepare=False).fetchall()
        return [int(r[0]) for r in rows]

    def exact_search(self, vector: np.ndarray, k: int) -> list[int]:
        """The exact answer through Postgres itself: no index may serve the order."""
        with self.db.transaction():
            for setting in ("enable_indexscan", "enable_bitmapscan"):
                self.db.execute(f"SET LOCAL {setting} = off")
            self.db.execute("SET LOCAL enable_seqscan = on")
            rows = self.db.execute(self.query(k, None), (vector,), prepare=False).fetchall()
        return [int(r[0]) for r in rows]

    def plan(self, variant: str, f: Filter | None, probe: np.ndarray) -> dict:
        """EXPLAIN (ANALYZE, BUFFERS) of one query under the variant's settings."""
        self._set(variant)
        rows = self.db.execute(sql.SQL("EXPLAIN (ANALYZE, BUFFERS) ") + self.query(10, f),
                               (probe,), prepare=False).fetchall()
        return {**self._nodes([r[0] for r in rows]), "analyzed": True}

    def lookup(self, ids: list[int]) -> dict[int, np.ndarray]:
        rows = self.db.execute(sql.SQL("SELECT id, embedding FROM {} WHERE id = ANY(%s)")
                               .format(self.table), ([int(i) for i in ids],)).fetchall()
        return {int(r[0]): _array(r[1]) for r in rows}

    def _many(self, statement: sql.Composed, rows: list[tuple]) -> None:
        with self.db.transaction(), self.db.cursor() as cur:  # one transaction per call
            cur.executemany(statement, rows)

    def insert(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> None:
        self._many(sql.SQL("INSERT INTO {} (id, embedding, division, type, severity, year) "
                           "VALUES (%s, %s, %s, %s, %s, %s)").format(self.table),
                   [(int(i), vectors[n], *meta.row(n).values()) for n, i in enumerate(ids)])

    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        self._many(sql.SQL("UPDATE {} SET embedding = %s WHERE id = %s").format(self.table),
                   [(v, int(i)) for i, v in zip(ids, vectors, strict=True)])

    def delete(self, ids: np.ndarray) -> None:
        self._many(sql.SQL("DELETE FROM {} WHERE id = %s").format(self.table),
                   [(int(i),) for i in ids])

    def maintain(self) -> dict[str, float]:
        start = time.perf_counter()
        self.db.execute(sql.SQL("VACUUM (ANALYZE) {}").format(self.table))
        return {"maintain_s": time.perf_counter() - start}

    def count(self) -> int:
        row = self.db.execute(sql.SQL("SELECT count(*) FROM {}").format(self.table)).fetchone()
        return int(row[0]) if row else 0

    def vacuum_counts(self) -> dict[str, int]:
        row = self.db.execute("SELECT autovacuum_count, autoanalyze_count, n_dead_tup FROM "
                              "pg_stat_user_tables WHERE relname = %s", (self.obj,)).fetchone()
        return dict(zip(("autovacuum", "autoanalyze", "dead_tuples"),
                        [int(v) for v in row] if row else [0, 0, 0], strict=True))

    def info(self) -> dict:
        size = self.db.execute("SELECT pg_relation_size(to_regclass(%s))",
                               (f'"{self.obj}_hnsw"',)).fetchone() if self.indexed else None
        return {"plans": dict(self.plans), "hnsw_index_bytes": int(size[0]) if size and size[0]
                else 0, "btree": self.btree, **self.vacuum_counts()}

    def size_bytes(self) -> dict[str, int]:
        row = self.db.execute("SELECT pg_total_relation_size(to_regclass(%s))",
                              (f'"{self.obj}"',)).fetchone()
        size = int(row[0]) if row and row[0] else 0
        return {"allocated": size, "apparent": size}

    def durability(self) -> dict:
        return {name: str(self.db.execute(f"SHOW {name}").fetchone()[0])  # type: ignore[index]
                for name in ("synchronous_commit", "fsync")}

    def floor(self) -> None:
        self.db.execute("SELECT 1").fetchall()

    def close(self) -> None:
        self.db.close()

    def spec(self) -> dict:
        return {"kind": "pg", "table": self.obj, "indexed": self.indexed, "btree": self.btree,
                "variants": list(self.variants)}


def pg_environment(db: psycopg.Connection) -> dict:
    """Server and extension versions and the hnsw settings. The cast loads the vector
    library into the session first: before it, pg_settings lists no hnsw setting."""
    db.execute("SELECT '[1]'::vector")
    rows = db.execute("SELECT name, setting, boot_val FROM pg_settings "
                      "WHERE name LIKE 'hnsw.%' ORDER BY name").fetchall()

    def one(text: LiteralString) -> str:
        row = db.execute(text).fetchone()
        return str(row[0]) if row else ""

    return {"pg_version": one("SHOW server_version"),
            "vector_version": one("SELECT extversion FROM pg_extension WHERE extname = 'vector'"),
            "hnsw_settings": [{"name": r[0], "setting": r[1], "boot_val": r[2]} for r in rows],
            "max_parallel_workers_per_gather": one("SHOW max_parallel_workers_per_gather")}

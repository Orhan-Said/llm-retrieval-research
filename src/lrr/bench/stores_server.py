"""Vector stores that run as servers in Docker: Qdrant and Postgres with pgvector.

Both start every build from nothing without a restart: Qdrant's drop() deletes the
collection and its folder, which is all its size covers, and Postgres's DROP TABLE
removes the relation whose size pg_total_relation_size reports for the new table.
"""

from __future__ import annotations

import subprocess
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql
from qdrant_client import QdrantClient, models

from lrr.bench.data import POSTGRES, QDRANT, BenchData
from lrr.bench.steps import StoreSteps


def container_bytes(container: str, path: str) -> dict[str, int]:
    """Disk blocks actually allocated inside the container, and the apparent size.
    The two differ where a server preallocates or memory-maps sparse files."""
    def du(flag: str) -> int:
        # `du` exits non-zero when a file vanishes while it walks the tree, which a
        # server that is merging segments causes. The total it prints is still the
        # sum of what it saw, so a failed walk is retried and the last one accepted.
        out = ""
        for _ in range(5):
            done = subprocess.run(["docker", "exec", container, "du", flag, path],
                                  capture_output=True, text=True, check=False)
            out = done.stdout
            if done.returncode == 0:
                break
            time.sleep(1.0)
        if not out.split():
            raise RuntimeError(f"du gave no size for {container}:{path}")
        return int(out.split()[-2])
    return {"allocated": du("-sk") * 1024, "apparent": du("-sb")}


SETTLE_STEP = 1.0     # seconds between two size readings
SETTLE_QUIET = 12.0   # the folder has settled once it has not changed for this long
SETTLE_LIMIT = 180.0  # give up waiting after this long
CONTAINER = "lrr-qdrant-1"


class QdrantStore(StoreSteps):
    """Qdrant over gRPC. `forced` lowers the indexing threshold so that an HNSW
    graph is built at every size; the default leaves small segments unindexed.
    `segments` asks for that many segments instead of Qdrant's own choice, which
    matters for recall: every segment has its own graph and each one is searched."""

    def __init__(self, forced: bool, segments: int = 0) -> None:
        self.forced = forced
        self.segments = segments
        self.name = ("qdrant" if not forced else
                     f"qdrant-hnsw-{segments}seg" if segments else "qdrant-hnsw")
        self.variants = ("default", "ef256", "ef1024", "exact")
        self.collection = self.name.replace("-", "_")
        self.client = QdrantClient(**QDRANT, prefer_grpc=True, timeout=120)

    def drop(self) -> None:
        self.client.delete_collection(self.collection)

    def build(self, data: BenchData) -> dict[str, float]:
        n, dim = data.vectors.shape
        start = time.perf_counter()
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.DOT),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=1, default_segment_number=self.segments or None)
            if self.forced else None,
        )
        self.client.upload_collection(self.collection, vectors=data.vectors, ids=range(n),
                                      batch_size=256, wait=True)
        loaded = time.perf_counter()
        ready = self._wait_until_optimised(n if self.forced else 0)
        return {"load_s": loaded - start, "index_s": ready - loaded,
                "settle_s": time.perf_counter() - ready}

    def _wait_until_optimised(self, must_index: int, timeout: float = 900.0) -> float:
        """Return the moment the collection turned green and then stayed green for
        two seconds (the optimiser starts after a delay, so one green is not proof).
        The two seconds of watching are reported apart and not counted as build."""
        deadline = time.monotonic() + timeout
        green_since: float | None = None
        while True:
            got = self.client.get_collection(self.collection)
            done = str(got.status).endswith("green") and (
                (got.indexed_vectors_count or 0) >= must_index)
            now = time.perf_counter()
            green_since = (green_since or now) if done else None
            if green_since is not None and now - green_since >= 2.0:
                return green_since
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.collection}: {got.status}, "
                                   f"{got.indexed_vectors_count} indexed")
            time.sleep(0.05)

    def search(self, vector: np.ndarray, k: int, variant: str) -> list[int]:
        if variant == "default":
            params = None
        elif variant == "exact":
            params = models.SearchParams(exact=True)
        else:  # "ef256" and the like
            params = models.SearchParams(hnsw_ef=int(variant.removeprefix("ef")))
        found = self.client.query_points(self.collection, query=vector, limit=k,
                                         with_payload=False, search_params=params)
        return [int(p.id) for p in found.points]

    def floor(self) -> None:
        self.client.collection_exists(self.collection)

    def _folder(self) -> str:
        return f"/qdrant/storage/collections/{self.collection}"

    def settle(self) -> dict[str, float]:
        """Wait until the collection folder stops changing. A collection that reports
        green still holds the segments its optimiser has just replaced; they go a few
        seconds later (about six in a 150-second watch at 34,400 points), so a reading
        taken at once can be several times the settled size. `settle_wait_s` is when
        the last change was seen."""
        start = time.perf_counter()
        last, changed_at = container_bytes(CONTAINER, self._folder()), 0.0
        while True:
            elapsed = time.perf_counter() - start
            if elapsed - changed_at >= SETTLE_QUIET or elapsed >= SETTLE_LIMIT:
                break
            time.sleep(SETTLE_STEP)
            now = container_bytes(CONTAINER, self._folder())
            if now != last:
                last, changed_at = now, time.perf_counter() - start
        return {"settle_wait_s": round(changed_at, 1)}

    def size_bytes(self) -> dict[str, int]:
        """The collection folder, and within it the segments and the write-ahead log
        of its one shard (`0`, the only shard on a single node)."""
        whole = container_bytes(CONTAINER, self._folder())
        segments = container_bytes(CONTAINER, f"{self._folder()}/0/segments")
        wal = container_bytes(CONTAINER, f"{self._folder()}/0/wal")
        return {**whole, "segments_allocated": segments["allocated"],
                "wal_allocated": wal["allocated"]}

    def info(self) -> dict:
        got = self.client.get_collection(self.collection)
        return {"status": str(got.status), "points": got.points_count,
                "indexed_vectors": got.indexed_vectors_count, "segments": got.segments_count,
                "indexing_threshold_kb": got.config.optimizer_config.indexing_threshold,
                "hnsw": got.config.hnsw_config.model_dump(exclude_none=True),
                "size_scope": "the collection folder: segments, write-ahead log and metadata"}


def plan_nodes(lines: list[str]) -> list[str]:
    """The plan's nodes (its first line and every line starting with '->'), without
    the detail lines such as 'Sort Key:' that can push the scan out of a fixed slice."""
    stripped = [line.strip() for line in lines]
    return [line[:120] for i, line in enumerate(stripped) if i == 0 or line.startswith("->")]


class PgvectorStore(StoreSteps):
    """Postgres 17 with pgvector: a sequential scan, an HNSW index at its defaults
    (m=16, ef_construction=64), or a denser HNSW graph when `m` is given.

    Queries are not prepared. A prepared statement keeps the plan it was given
    under an earlier hnsw.ef_search, since SET does not invalidate cached plans, so
    which plan ran would depend on the client and the order of the settings. Planned
    afresh, every query runs the plan EXPLAIN records for its setting."""

    def __init__(self, indexed: bool, m: int = 0, ef_construction: int = 0) -> None:
        self.indexed = indexed
        self.graph = (m, ef_construction)
        self.name = ("pgvector" if not indexed else
                     f"pgvector-hnsw-m{m}" if m else "pgvector-hnsw")
        self.variants = ("ef40", "ef200", "ef1000") if indexed else ("exact",)
        self.table = sql.Identifier(self.name.replace("-", "_"))
        self.index = sql.Identifier(self.name.replace("-", "_") + "_hnsw")
        self.db = psycopg.connect(POSTGRES, autocommit=True)
        self.db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.db)
        self.current = ""
        self.plans: dict[str, list[str]] = {}

    def query(self, k: int) -> sql.Composed:
        """LIMIT is written into the statement: as a parameter it would be unknown to
        the planner once psycopg prepares the query, and the index might be skipped."""
        return sql.SQL("SELECT id FROM {} ORDER BY embedding <#> %s LIMIT {}").format(
            self.table, sql.Literal(k))

    def drop(self) -> None:
        self.db.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(self.table))

    def build(self, data: BenchData) -> dict[str, float]:
        dim = data.vectors.shape[1]
        start = time.perf_counter()
        self.db.execute(sql.SQL("CREATE TABLE {} (id int PRIMARY KEY, embedding vector({}))")
                        .format(self.table, sql.Literal(dim)))
        copy_in = sql.SQL("COPY {} (id, embedding) FROM STDIN WITH (FORMAT BINARY)")
        with self.db.cursor() as cur, cur.copy(copy_in.format(self.table)) as copy:
            copy.set_types(["int4", "vector"])
            for i, vector in enumerate(data.vectors):
                copy.write_row((i, vector))
        loaded = time.perf_counter()
        if self.indexed:
            m, ef_construction = self.graph
            options = (sql.SQL(" WITH (m = {}, ef_construction = {})")
                       .format(sql.Literal(m), sql.Literal(ef_construction)) if m else sql.SQL(""))
            self.db.execute(sql.SQL("CREATE INDEX {} ON {} USING hnsw (embedding vector_ip_ops)")
                            .format(self.index, self.table) + options)
        self.db.execute(sql.SQL("ANALYZE {}").format(self.table))
        self.current = ""
        self.plans = {}
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def _set(self, variant: str) -> None:
        if variant.startswith("ef"):
            self.db.execute(sql.SQL("SET hnsw.ef_search = {}")
                            .format(sql.Literal(int(variant[2:]))))
        self.current = variant

    def use_variant(self, variant: str, probe: np.ndarray, k: int) -> None:
        """Apply the setting, then record the plan Postgres picks under it for the
        statement the timed queries run, with the pass's first query as parameter."""
        self._set(variant)
        plan = self.db.execute(sql.SQL("EXPLAIN ") + self.query(k), (probe,),
                               prepare=False).fetchall()
        self.plans = {**self.plans, variant: plan_nodes([r[0] for r in plan])}

    def search(self, vector: np.ndarray, k: int, variant: str) -> list[int]:
        if variant != self.current:
            self._set(variant)
        rows = self.db.execute(self.query(k), (vector,), prepare=False).fetchall()
        return [int(r[0]) for r in rows]

    def floor(self) -> None:
        self.db.execute("SELECT 1").fetchall()

    def size_bytes(self) -> dict[str, int]:
        row = self.db.execute(sql.SQL("SELECT pg_total_relation_size({}::regclass)")
                              .format(sql.Literal(self.table.as_string()))).fetchone()
        size = int(row[0]) if row else 0
        return {"allocated": size, "apparent": size}

    def info(self) -> dict:
        """The plan recorded for each setting used since the build, and the size of
        the HNSW index."""
        size = self.db.execute("SELECT pg_relation_size(to_regclass(%s))",
                               (self.index.as_string(),)).fetchone() if self.indexed else None
        return {"plans": dict(self.plans),
                "hnsw_index_bytes": int(size[0]) if size and size[0] else 0,
                "size_scope": ("table, its indexes and TOAST (pg_total_relation_size), "
                               "without WAL")}

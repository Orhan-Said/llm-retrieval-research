"""The hybrid stores: the study's in-process hybrid, and BM25 from an extension fused
with a pgvector scan in one SQL statement.

Every hybrid is handed the same query vector, computed outside the database once per
process, so hybrid latency excludes embedding the question. Every hybrid returns its
whole fused list (up to 2 x POOL chunks), as the published hybrid hands all of it to
`chunk_result`; `k` is the keyword depth and does not cut it. `parts` gives the lexical
and vector rankings apart and the zero rows the lexical part dropped, for the quality
rows (`lexical_chunks`, `vector_recall@30`, `zero_dropped`).
"""

from __future__ import annotations

import time

from psycopg import sql

from lrr.bench.steps import StoreSteps
from lrr.next.pg_bm25 import pgbase
from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.inputs import Inputs, sent
from lrr.next.pg_bm25.pg import Server
from lrr.next.pg_bm25.pgbase import PgStore, drop_zero
from lrr.next.pg_bm25.settings import (
    EMBEDDER,
    HNSW_EF_CONSTRUCTION,
    HNSW_M,
    K1,
    PARADEDB_PRIMARY,
    PARALLEL_PAR2,
    POOL,
    RRF_K,
    TEXTSEARCH_CONFIG,
    B,
    Query,
    Ranking,
)
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_fts


class StudyHybrid(StoreSteps):
    """`methods.fused` over an `Index` of the size's chunks, with FTS5 in memory and the
    cached vectors, as the published hybrid ranks."""

    name = "study-hybrid"
    variants = ("terms",)

    def __init__(self) -> None:
        self.index: Index | None = None

    def drop(self) -> None:
        self.index = None

    def build(self, inputs: Inputs) -> dict[str, float]:
        start = time.perf_counter()
        self.index = Index(f"vault-{inputs.size}", {}, inputs.chunks, inputs.vectors, EMBEDDER,
                           build_fts(inputs.chunks))
        return {"load_s": time.perf_counter() - start, "index_s": 0.0}

    def rank(self, query: Query, k: int, variant: str) -> Ranking:
        assert self.index is not None, "build first"
        return Ranking(tuple(methods.fused(self.index, query.text, POOL, qv=query.vector)))

    def search(self, query: Query, k: int, variant: str) -> list[int]:
        return self.rank(query, k, variant).ids

    def parts(self, query: Query, _variant: str) -> tuple[list[int], list[int], int]:
        assert self.index is not None, "build first"
        return ([i for i, _ in self.index.bm25(query.text, POOL)],
                [i for i, _ in self.index.dense(query.vector, POOL)], 0)

    def size_bytes(self) -> dict[str, int]:
        return {"allocated": 0, "apparent": 0}

    def info(self) -> dict:
        return {"index": "in process: FTS5 in memory and NumPy dense, rrf of 30 each",
                "size_scope": "in memory, not measured"}


class PgHybrid(PgStore):
    """(id, body, embedding) with the extension's primary BM25 index and no vector index
    (exact scan), or an HNSW index (`hnsw`)."""

    def __init__(self, name: str, server: Server, hnsw: bool) -> None:
        if hnsw:
            variants: tuple[str, ...] = ("question-ef40", "question-ef1000")
        elif server == "paradedb":
            variants = ("question", "terms", "question-par2")
        else:
            variants = ("question", "terms")
        super().__init__(name, server, variants, vectors=True)
        self.hnsw = hnsw
        self.exact = not hnsw
        self.vector_index = q.index_name(self.table, "hnsw")
        self.notices: list[str] = []

    def statement(self, query: Query, k: int, variant: str) -> tuple[sql.Composed, dict]:
        params = {"q": sent(query, self.kind(variant)), "v": query.vector}
        if self.server == "textsearch":
            return q.hybrid_textsearch(self.table, self.index, POOL, RRF_K, self.exact), params
        return q.hybrid_paradedb(self.table, POOL, RRF_K, self.exact), params

    def apply(self, variant: str) -> None:
        """ef_search for the HNSW variants; two parallel workers for `question-par2` and
        the server's own value for every other variant."""
        if self.hnsw:
            ef = int(variant.rsplit("-ef", 1)[1])
            self.db.execute(sql.SQL("SET hnsw.ef_search = {}").format(sql.Literal(ef)))
        elif self.server == "paradedb":
            self.db.execute(sql.SQL("SET max_parallel_workers_per_gather = {}").format(
                sql.Literal(PARALLEL_PAR2)) if variant.endswith("-par2")
                else sql.SQL("RESET max_parallel_workers_per_gather"))
        self.current = variant

    def parts(self, query: Query, variant: str) -> tuple[list[int], list[int], int]:
        """The lexical and the vector part of the statement, run apart under the
        variant's setting, and the zero rows the statement drops from the lexical part."""
        if variant != self.current:
            self.apply(variant)
        words: dict[str, object] = {"q": sent(query, self.kind(variant))}
        dropped = 0
        if self.server == "textsearch":
            hits, dropped = drop_zero(self.execute(
                q.textsearch_rank(self.table, self.index, POOL), words))
            lexical = [i for i, _ in hits]
        else:
            lexical = [int(r[0]) for r in self.execute(q.paradedb_rank(self.table, POOL), words)]
        vector = [int(r[0]) for r in self.execute(q.vector_rank(self.table, POOL, self.exact),
                                                  {"v": query.vector})]
        return lexical, vector, dropped

    def build(self, inputs: Inputs) -> dict[str, float]:
        start = time.perf_counter()
        self.create_table(inputs, "text", vectors=True)
        loaded = time.perf_counter()
        if self.server == "textsearch":
            pgbase.textsearch_index(self.db, self.table, self.index, TEXTSEARCH_CONFIG, K1, B)
        else:
            self.notices = pgbase.paradedb_index(self.db, self.table, self.index,
                                                 PARADEDB_PRIMARY)
        lexical = time.perf_counter()
        if self.hnsw:
            self.db.execute(sql.SQL("CREATE INDEX {} ON {} USING hnsw (embedding vector_ip_ops) "
                                    "WITH (m = {}, ef_construction = {})").format(
                sql.Identifier(self.vector_index), sql.Identifier(self.table),
                sql.Literal(HNSW_M), sql.Literal(HNSW_EF_CONSTRUCTION)))
        self.analyze()
        done = time.perf_counter()
        return {"load_s": loaded - start, "index_s": lexical - loaded,
                "vector_index_s": done - lexical}

    def settle(self) -> dict[str, float]:
        return pgbase.paradedb_settle(self.db, self.index) if self.server == "paradedb" else {}

    def info(self) -> dict:
        state = (pgbase.textsearch_state(self.db, self.index) if self.server == "textsearch"
                 else pgbase.paradedb_info(self.db, self.index))
        return {**self.base_info(), **state,
                "hnsw_index_bytes": self.relation_bytes(self.vector_index) if self.hnsw else 0,
                "index": ("bm25 primary and HNSW (m 16, ef_construction 64)" if self.hnsw
                          else "bm25 primary, exact vector scan"),
                "notices": list(self.notices)}

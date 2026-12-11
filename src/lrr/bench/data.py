"""Vectors, queries and exact answers shared by every storage back end."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lrr.corpus import chunk_documents, load_documents, load_questions
from lrr.embed import embed

K = 10
QUESTIONS = "vault-S"  # every vault size is asked the same questions, from one file
CHUNK = (256, 32)

# Connection settings match docker-compose.yml; nothing here leaves localhost.
POSTGRES = "host=127.0.0.1 port=55432 dbname=lrr user=lrr password=lrr-local-only"
QDRANT = {"host": "127.0.0.1", "port": 56333, "grpc_port": 56334}
NEO4J = ("bolt://127.0.0.1:57687", ("neo4j", "lrr-local-only"))


@dataclass(frozen=True)
class BenchData:
    size: str
    texts: list[str]
    docs: list[str]
    vectors: np.ndarray        # (n, d), unit length, float32
    queries: list[str]
    query_vectors: np.ndarray  # (q, d), unit length, float32
    kth: np.ndarray            # exact score of the k-th best row, per query

    def recall(self, query: int, rows: list[int]) -> float:
        """Share of the exact top-k found. Scored by value, so ties cannot lower it."""
        valid = [r for r in dict.fromkeys(rows) if 0 <= r < len(self.vectors)]
        scores = self.vectors[valid] @ self.query_vectors[query]
        return float((scores >= self.kth[query] - 1e-5).sum()) / K


def exact_kth(vectors: np.ndarray, query_vectors: np.ndarray, k: int = K) -> np.ndarray:
    scores = query_vectors @ vectors.T
    return np.sort(scores, axis=1)[:, -k]


def load(size: str, embedder: str = "bge-base") -> BenchData:
    """Chunks of the vault at one size and the 180 vault questions as queries."""
    docs = load_documents(f"vault-{size}")
    chunks = chunk_documents(docs, *CHUNK)
    vectors = embed([c.text for c in chunks], embedder)
    queries = [q["question"] for q in load_questions(QUESTIONS)]
    query_vectors = embed(queries, embedder, query=True)
    return BenchData(size, [c.text for c in chunks], [c.doc for c in chunks], vectors,
                     queries, query_vectors, exact_kth(vectors, query_vectors))

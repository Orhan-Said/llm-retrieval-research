"""BM25 in NumPy over FTS5's own token streams, and the study's fusion with it.

`ReferenceBm25` scores the same tokens as SQLite with two IDF formulas, so the IDF and
the stop words can be told apart from tokenisation: FTS5's `ln((N - n + 0.5) / (n +
0.5))`, floored at 1e-6 as FTS5 floors it, and Lucene's `ln(1 + (N - n + 0.5) / (n +
0.5))`, which both extensions use. Lengths are exact, as in FTS5. `LuceneHybrid` is the
study's reciprocal rank fusion with Lucene's IDF in place of FTS5's (hypothesis H4).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import scipy.sparse as sp

from lrr.bench.steps import StoreSteps
from lrr.next.pg_bm25.inputs import Inputs
from lrr.next.pg_bm25.settings import K1, POOL, RRF_K, B, Query, Ranking
from lrr.retrieval import methods

Idf = Literal["fts5", "lucene"]
FTS5_IDF_FLOOR = 1e-6  # sqlite/ext/fts5/fts5_aux.c: an IDF at or below zero becomes this


def term_matrix(tokens: list[list[str]]) -> tuple[sp.csr_matrix, dict[str, int], np.ndarray]:
    """Chunks by terms, term counts as values, the vocabulary and each chunk's length."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, stream in enumerate(tokens):
        for token in stream:
            rows.append(i)
            cols.append(vocab.setdefault(token, len(vocab)))
    matrix = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                           shape=(len(tokens), max(len(vocab), 1)))
    matrix.sum_duplicates()
    lengths = np.array([len(stream) for stream in tokens], dtype=float)
    return matrix, vocab, lengths


def query_ids(tokens: list[str] | tuple[str, ...], vocab: dict[str, int]) -> list[int]:
    """Term ids of the query's tokens, duplicates kept; a token no chunk holds adds
    nothing to any score and is left out."""
    return [vocab[token] for token in tokens if token in vocab]


def bm25_scores(tf: sp.csr_matrix, lengths: np.ndarray, query: list[int], idf: Idf) -> np.ndarray:
    """BM25 of every chunk for the query term ids, k1 1.2 and b 0.75."""
    n_chunks = int(lengths.size)
    scores = np.zeros(n_chunks)
    if not query or n_chunks == 0:
        return scores
    columns = tf[:, sorted(set(query))].tocsc()
    norm = K1 * (1 - B + B * lengths / lengths.mean())
    for j, term in enumerate(sorted(set(query))):
        column = columns[:, j]
        holders = column.indices
        counts = column.data
        ratio = (n_chunks - holders.size + 0.5) / (holders.size + 0.5)
        weight = (max(np.log(ratio), FTS5_IDF_FLOOR) if idf == "fts5"
                  else float(np.log(1 + ratio)))
        repeats = query.count(term)
        scores[holders] += repeats * weight * counts * (K1 + 1) / (counts + norm[holders])
    return scores


def top(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """The k best chunks that match at all, score descending, then the smaller id."""
    matching = np.flatnonzero(scores > 0)
    order = sorted(matching.tolist(), key=lambda i: (-scores[i], i))[:k]
    return [(int(i), float(scores[i])) for i in order]


class ReferenceBm25(StoreSteps):
    name = "reference"
    variants = ("fts5-idf", "lucene-idf", "fts5-idf-nostop")

    def __init__(self) -> None:
        self.full: tuple[sp.csr_matrix, dict[str, int], np.ndarray] | None = None
        self.nostop: tuple[sp.csr_matrix, dict[str, int], np.ndarray] | None = None

    def drop(self) -> None:
        self.full = self.nostop = None

    def build(self, inputs: Inputs) -> dict[str, float]:
        self.full = term_matrix(inputs.tokens)
        self.nostop = term_matrix(inputs.tokens_nostop)
        return {}

    def rank(self, query: Query, k: int, variant: str) -> Ranking:
        assert self.full is not None and self.nostop is not None, "build first"
        if variant == "fts5-idf-nostop":
            matrix, vocab, lengths = self.nostop
            tokens = query.fts5_nostop
        else:
            matrix, vocab, lengths = self.full
            tokens = query.fts5
        idf: Idf = "lucene" if variant == "lucene-idf" else "fts5"
        scores = bm25_scores(matrix, lengths, query_ids(tokens, vocab), idf)
        return Ranking(tuple(top(scores, k)))

    def search(self, query: Query, k: int, variant: str) -> list[int]:
        return self.rank(query, k, variant).ids

    def size_bytes(self) -> dict[str, int]:
        return {"allocated": 0, "apparent": 0}

    def info(self) -> dict:
        return {"index": "NumPy BM25 over FTS5 porter unicode61 tokens, exact lengths",
                "size_scope": "in memory, not measured"}


class LuceneHybrid(StoreSteps):
    """`methods.rrf` of the reference BM25 with Lucene's IDF and the NumPy dense
    ranking, POOL each, as the study's hybrid fuses FTS5 and dense."""

    name = "study-hybrid-lucene"
    variants = ("terms",)

    def __init__(self) -> None:
        self.lexical = ReferenceBm25()
        self.vectors: np.ndarray | None = None

    def drop(self) -> None:
        self.lexical.drop()
        self.vectors = None

    def build(self, inputs: Inputs) -> dict[str, float]:
        self.lexical.build(inputs)
        self.vectors = inputs.vectors
        return {}

    def parts(self, query: Query, _variant: str) -> tuple[list[int], list[int], int]:
        assert self.vectors is not None, "build first"
        lexical = self.lexical.rank(query, POOL, "lucene-idf").ids
        scores = self.vectors @ query.vector
        vector = [int(i) for i in np.argsort(-scores, kind="stable")[:POOL]]
        return lexical, vector, 0

    def rank(self, query: Query, k: int, variant: str) -> Ranking:
        """The whole fused list, as `StudyHybrid` returns it; `k` does not cut it."""
        lexical, vector, _ = self.parts(query, variant)
        return Ranking(tuple(methods.rrf([lexical, vector], RRF_K)))

    def search(self, query: Query, k: int, variant: str) -> list[int]:
        return self.rank(query, k, variant).ids

    def size_bytes(self) -> dict[str, int]:
        return {"allocated": 0, "apparent": 0}

    def info(self) -> dict:
        return {"index": "rrf of NumPy BM25 (Lucene IDF) and NumPy dense, 30 each",
                "size_scope": "in memory, not measured"}

"""What every store is built from and asked with: the chunks of one vault size in each
text form a store may index, and the questions in each form a store may be sent.

Chunks and their vectors come from the same calls as `lrr.bench.data.load` and
`lrr.retrieval.index.build_index` (256 tokens, overlap 32, cached bge-base vectors).
Each question's vector is computed once per process from the single text with the
cache off, as `lrr.retrieval.methods.query_vector` computes it for the published hybrid.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lrr.bench.data import CHUNK, QUESTIONS, BenchData
from lrr.corpus import Chunk, chunk_documents, load_documents, load_questions
from lrr.embed import embed
from lrr.next.pg_bm25.analysis import (
    Executes,
    drop_stop,
    fts5_query_tokens,
    fts5_tokens,
    presplit,
    stop_set,
)
from lrr.next.pg_bm25.settings import EMBEDDER, Query
from lrr.retrieval.index import query_terms

FORMS = ("text", "presplit", "fts5", "fts5-nostop")


@dataclass(frozen=True, eq=False)
class Inputs:
    size: str
    chunks: list[Chunk]
    vectors: np.ndarray
    presplit: list[str]
    tokens: list[list[str]]  # FTS5 porter unicode61, in order, duplicates kept
    tokens_nostop: list[list[str]]  # the same without the english stop words
    stop: frozenset[str]

    @property
    def texts(self) -> list[str]:
        return [c.text for c in self.chunks]

    @property
    def docs(self) -> list[str]:
        return [c.doc for c in self.chunks]

    def body(self, form: str) -> list[str]:
        """The text a store indexes in its `body` column."""
        if form == "text":
            return self.texts
        if form == "presplit":
            return self.presplit
        if form == "fts5":
            return [" ".join(t) for t in self.tokens]
        if form == "fts5-nostop":
            return [" ".join(t) for t in self.tokens_nostop]
        raise ValueError(f"unknown text form {form!r}; known: {', '.join(FORMS)}")

    def as_bench(self) -> BenchData:
        """The published stores' build input: texts, notes and vectors, no queries."""
        empty = np.empty((0, self.vectors.shape[1]), dtype=np.float32)
        return BenchData(self.size, self.texts, self.docs, self.vectors, [], empty,
                         np.empty(0, dtype=np.float32))


def make_query(qid: str, text: str, vector: np.ndarray, stop: frozenset[str]) -> Query:
    terms = query_terms(text)
    tokens = fts5_query_tokens(terms)
    return Query(qid, text, vector, tuple(terms), tuple(tokens),
                 tuple(drop_stop(tokens, terms, stop)))


def sent(query: Query, kind: str) -> str:
    """The string a variant sends: the question, or a space-joined token form."""
    if kind == "question":
        return query.text
    if kind == "terms":
        return " ".join(query.terms)
    if kind == "fts5":
        return " ".join(query.fts5)
    if kind == "fts5-nostop":
        return " ".join(query.fts5_nostop)
    raise ValueError(f"unknown query input {kind!r}")


def questions(limit: int | None = None) -> list[dict]:
    """The 180 vault questions in file order, or the first `limit` for a trial."""
    found = load_questions(QUESTIONS)
    return found[:limit] if limit else found


def load_inputs(size: str, conn: Executes, asked: Sequence[dict]) -> Inputs:
    """The chunks of vault `size` in every form; `conn` is the textsearch server, whose
    english stemmer names the stop words."""
    chunks = chunk_documents(load_documents(f"vault-{size}"), *CHUNK)
    texts = [c.text for c in chunks]
    vectors = embed(texts, EMBEDDER)
    tokens = fts5_tokens(texts)
    raw = fts5_tokens(texts, porter=False)
    vocab = {t for stream in raw for t in stream} | {
        t for q in asked for t in query_terms(q["question"])}
    stop = stop_set(conn, sorted(vocab))
    return Inputs(size, chunks, vectors, [presplit(t) for t in texts], tokens,
                  [drop_stop(s, r, stop) for s, r in zip(tokens, raw, strict=True)], stop)


def make_queries(asked: Sequence[dict], stop: frozenset[str]) -> list[Query]:
    """Each question with its single-text query vector."""
    return [make_query(q["id"], q["question"],
                       embed([q["question"]], EMBEDDER, query=True, cache=False)[0], stop)
            for q in asked]

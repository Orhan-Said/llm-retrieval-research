"""The shared index every retrieval method reads: chunks, vectors, BM25, link graph.

Method comparisons use exact vector search (a NumPy dot product) and SQLite
FTS5, so differences between methods are not caused by an approximate index.
Storage back ends are compared separately in `lrr.bench`.
"""

from __future__ import annotations

import sqlite3
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lrr.corpus import ROOT, Chunk, check_corpus, chunk_documents, load_documents
from lrr.embed import embed
from lrr.vault.parse import Vault, load_vault


def _token_char(ch: str) -> bool:
    """What FTS5's unicode61 tokenizer keeps inside a token: letters, numbers and
    private-use characters, plus combining marks, which it folds away with the
    accents (remove_diacritics is on by default)."""
    category = unicodedata.category(ch)
    return category[0] in "LN" or category in ("Co", "Mn")


def query_terms(query: str) -> list[str]:
    """The query's words, split where the index splits text. An ASCII-only split
    cut 'Cái' into 'C' and 'i', so an accented word could never match; each term is
    quoted later, so FTS5 folds case and accents on both sides in the same way."""
    words: list[str] = []
    current: list[str] = []
    for ch in f"{query} ":
        if _token_char(ch):
            current.append(ch)
        elif current:
            words.append("".join(current).lower())
            current = []
    return list(dict.fromkeys(words))


@dataclass
class Index:
    corpus: str
    docs: dict[str, str]
    chunks: list[Chunk]
    vectors: np.ndarray
    embedder: str
    fts: sqlite3.Connection
    vault: Vault | None = None
    by_doc: dict[str, list[int]] = field(default_factory=dict)
    # Derived structures (the link-graph matrix) live and die with their index;
    # a module-level cache keyed by id() could hand a new index a freed one's graph.
    cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def dense(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores = self.vectors @ query_vector
        top = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in top]

    def bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        terms = query_terms(query)
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.fts.execute(
            "SELECT rowid, bm25(chunks) FROM chunks WHERE chunks MATCH ? "
            "ORDER BY bm25(chunks), rowid LIMIT ?", (match, k)).fetchall()
        return [(int(rowid) - 1, -float(score)) for rowid, score in rows]


def build_fts(chunks: list[Chunk], path: str = ":memory:") -> sqlite3.Connection:
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("CREATE VIRTUAL TABLE chunks USING fts5(text, tokenize='porter unicode61')")
    db.executemany("INSERT INTO chunks(rowid, text) VALUES (?, ?)",
                   [(i + 1, c.text) for i, c in enumerate(chunks)])
    db.commit()
    return db


def build_index(corpus: str, size: int = 256, overlap: int = 32,
                embedder: str = "bge-base") -> Index:
    docs = load_documents(check_corpus(corpus))
    chunks = chunk_documents(docs, size, overlap)
    vectors = embed([c.text for c in chunks], embedder)
    vault = None
    if corpus.startswith("vault-"):
        vault = load_vault(ROOT / "data" / "vault" / corpus.removeprefix("vault-"))
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc, []).append(i)
    return Index(corpus, docs, chunks, vectors, embedder, build_fts(chunks), vault, by_doc)

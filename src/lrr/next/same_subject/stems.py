"""Word stems and chunk document frequency, read with the index's own tokenizer.

The keyword index stems with Porter (`porter unicode61`), so a surface word list says
little about what BM25 matches: "Paegatrus" is stored as "paegatru". Stems come from
an `fts5vocab` table over the same tokenizer, and chunk df from a quoted MATCH, which
stems the query the way the index stems the text.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence

from lrr.corpus import Chunk
from lrr.retrieval.index import build_fts

TOKENIZER = "porter unicode61"  # as lrr.retrieval.index.build_fts


def stems(texts: Sequence[str]) -> list[frozenset[str]]:
    """The stems of each text, in order."""
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE VIRTUAL TABLE t USING fts5(text, tokenize='{TOKENIZER}')")
    db.executemany("INSERT INTO t(rowid, text) VALUES (?, ?)",
                   [(i + 1, text) for i, text in enumerate(texts)])
    db.execute("CREATE VIRTUAL TABLE v USING fts5vocab(t, 'instance')")
    found: list[set[str]] = [set() for _ in texts]
    for term, doc in db.execute("SELECT term, doc FROM v"):
        found[int(doc) - 1].add(str(term))
    db.close()
    return [frozenset(s) for s in found]


def question_stems(questions: Sequence[dict]) -> frozenset[str]:
    """Every stem of every question text, answerable or not."""
    return frozenset().union(*stems([q["question"] for q in questions]))


def df_in(fts: sqlite3.Connection, terms: Iterable[str]) -> dict[str, int]:
    """Chunks of an index's FTS5 table (`lrr.retrieval.index.build_fts`) that match each
    term. The term is quoted, so FTS5 stems it as it stemmed the chunks."""
    return {term: int(fts.execute("SELECT count(*) FROM chunks WHERE chunks MATCH ?",
                                  (f'"{term}"',)).fetchone()[0]) for term in terms}


def chunk_df(chunks: Sequence[Chunk], terms: Iterable[str]) -> dict[str, int]:
    """Chunk df of each term over these chunks."""
    fts = build_fts(list(chunks))
    try:
        return df_in(fts, terms)
    finally:
        fts.close()

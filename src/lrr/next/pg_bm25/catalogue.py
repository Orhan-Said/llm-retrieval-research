"""Which stores each part of the follow-up runs (from the design), and which index
each Postgres variant's plan must read.

Stores open their connections when made, so a part's stores are made when the part
starts and dropped when it ends.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from lrr.corpus import ROOT
from lrr.next.common import RESULTS_ENV
from lrr.next.pg_bm25.reference import LuceneHybrid, ReferenceBm25
from lrr.next.pg_bm25.settings import (
    ENGLISH_CONFIG,
    K1,
    PARADEDB_NOSTEM,
    PARADEDB_PRIMARY,
    PARADEDB_STOP,
    PARADEDB_WHITESPACE,
    SWEEP,
    TEXTSEARCH_CONFIG,
    B,
)
from lrr.next.pg_bm25.stores_hybrid import PgHybrid, StudyHybrid
from lrr.next.pg_bm25.stores_lexical import (
    FtsRerun,
    ParadedbStore,
    SqliteRerun,
    TextsearchStore,
)
from lrr.next.pg_bm25.stores_split import COLUMNS, SplitFts

PARTS = ("lexical", "analysis", "hybrid")
TIMED_PARTS = ("lexical", "hybrid")
BOTH = ("question", "terms")


def store_dir(size: str, environ: Mapping[str, str] = os.environ) -> Path:
    """Where the FTS5 database file goes: data/index (git-ignored) in a full run, the
    trial folder in a trial."""
    if environ.get(RESULTS_ENV):
        return Path(environ[RESULTS_ENV]) / "index" / size
    return ROOT / "data" / "index" / "next" / "pg_bm25" / size


def lexical(size: str) -> list[Any]:
    return [SqliteRerun(store_dir(size)), FtsRerun(),
            TextsearchStore("pg_textsearch", TEXTSEARCH_CONFIG, "text", K1, B, BOTH),
            TextsearchStore("pg_textsearch-english", ENGLISH_CONFIG, "text", K1, B, BOTH),
            ParadedbStore("paradedb", PARADEDB_PRIMARY, "text", BOTH)]


def analysis(_size: str) -> list[Any]:
    sweep = [TextsearchStore(f"pg_textsearch-k{k1}-b{b}", TEXTSEARCH_CONFIG, "text", k1, b,
                             ("question",)) for k1, b in SWEEP]
    return [SplitFts(),
            TextsearchStore("pg_textsearch-presplit", TEXTSEARCH_CONFIG, "presplit", K1, B,
                            ("terms",)),
            TextsearchStore("pg_textsearch-fts5tok", "simple", "fts5", K1, B, ("fts5",)),
            ParadedbStore("paradedb-fts5tok", PARADEDB_WHITESPACE, "fts5", ("fts5",)),
            ParadedbStore("paradedb-stop", PARADEDB_STOP, "text", ("question",)),
            ParadedbStore("paradedb-nostem", PARADEDB_NOSTEM, "text", ("question",)),
            *sweep, ReferenceBm25(), LuceneHybrid()]


def hybrid(_size: str) -> list[Any]:
    return [StudyHybrid(), PgHybrid("pg_textsearch-hybrid", "textsearch", hnsw=False),
            PgHybrid("pg_textsearch-hybrid-hnsw", "textsearch", hnsw=True),
            PgHybrid("paradedb-hybrid", "paradedb", hnsw=False)]


MAKERS: dict[str, Callable[[str], list[Any]]] = {"lexical": lexical, "analysis": analysis,
                                                 "hybrid": hybrid}


def postgres(store: Any) -> bool:
    return hasattr(store, "db") and not isinstance(store, SqliteRerun)


def expected_indexes(store: Any, variant: str) -> list[str]:
    """The indexes a variant's plan should read: the BM25 (or GIN) index, and the HNSW
    index for the approximate hybrid variants."""
    if isinstance(store, FtsRerun):
        return ["lexical_gin"]
    if isinstance(store, SplitFts):
        return [f"{store.table}_gin_{COLUMNS[variant][1]}"]
    if isinstance(store, PgHybrid) and store.hnsw:
        return [store.index, store.vector_index]
    return [store.index]

"""The fixed settings of the pg_bm25 follow-up, each with its reason, and the two small
records every store shares (a query and a ranking).

They were fixed in the design before any full run, and the decision rules
in `decide.py` were stated against them, so they must not change after a run.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from lrr.retrieval import methods

SLUG = "pg_bm25"
SIZES = ("S", "L", "XL")
EMBEDDER = "bge-base"  # the embedder of the published hybrid rows

# Depths and fusion. POOL and RRF_K are imported, so the one-statement hybrid matches the
# study's fusion by construction; they are neither tuned nor swept.
DEPTH = 30  # chunks per keyword query, as lrr.bench.run_lexical.DEPTH and the bm25 method
POOL = methods.POOL
RRF_K = methods.RRF_K
NOTES_K = 10  # notes kept after the fused chunks are ranked, as chunk_result keeps

# BM25 parameters: FTS5's fixed values, which both extensions take as their defaults.
K1, B = 1.2, 0.75
# The k1 and b sensitivity sweep on pg_textsearch: reported in full, no point selected.
SWEEP = ((0.9, 0.4), (1.5, 0.75), (1.2, 0.3), (1.2, 1.0))

# Repeats. Timed parts rebuild 5 times and query in 5 rounds, as the storage benchmark;
# quality passes rebuild twice, enough to see whether a rebuild changes a ranking.
BUILDS, ROUNDS = 5, 5
QUALITY_BUILDS = 2

# Decisions. 0.03 is the smallest round margin 160 paired questions can clear at S
# (half-widths 0.02 to 0.04) and lies just above the smallest difference the report
# calls measured (0.025); two claims per hypothesis, one per extension, so the
# decision interval is Bonferroni at 1 - 0.05 / 2.
MARGIN = 0.03
ALPHA = 0.05
PRIMARY_CLAIMS = 2
DECISION_LEVEL = round(1 - ALPHA / PRIMARY_CLAIMS, 10)  # 0.975, not its binary neighbour
LEVEL = 0.95  # the report's rule for every reading that is not a decision
OVERLAP_MIN = 0.8  # mean top10_overlap needed to write "behaves like FTS5's BM25"
RBO_P = 0.9  # rank-biased overlap persistence: about 90 percent of the weight on the top 10
RBO_DEPTH = 30
INTERACTION_SEED = 20261209  # lrr.stats.SEED
INTERACTION_DRAWS = 10_000  # lrr.stats.DRAWS

# The subgroup of H2a: a word character, a hyphen and a digit, as in INC-1083.
HYPHEN_NUMBER = re.compile(r"\w-\d")

# ParadeDB merges segments in the background; wait for this long a quiet spell, as
# lrr.bench.stores_server waits for Qdrant.
SETTLE_QUIET, SETTLE_LIMIT, SETTLE_STEP = 12.0, 180.0, 1.0

# EXPLAIN ANALYZE runs on the first questions of each Postgres variant only, because it
# adds per-row overhead and is read for shares, not for times.
EXPLAIN_QUESTIONS = 20
# How long the CPU use of other processes is sampled before every timed pass.
NOISE_WINDOW_S = 0.5

# Servers. The password is the compose file's local-only default unless the environment
# names another; it is never written into a row.
HOST = "127.0.0.1"
PORTS = {"textsearch": 55433, "paradedb": 55434}
DATABASE = USER = "lrr"
PASSWORD_ENV = "LRR_PG_BM25_PASSWORD"
# The session advisory lock every command and the Docker tests hold on both servers.
# Each command drops every pgbm25 object when it ends, and table names carry neither
# the size nor the stage, so two commands at once would drop each other's tables. Any
# fixed key will do: only this follow-up uses these two servers.
LOCK_KEY = 2026_1209_25
DEFAULT_PASSWORD = "lrr-local-only"  # docker-compose.yml, bound to 127.0.0.1 only

# Everything this follow-up creates on the servers starts with this prefix; the schema
# holds the published `lexical` names that FtsRerun inherits.
PREFIX = "pgbm25"
SCHEMA = "pgbm25"
NOSTOP_DICTIONARY = "public.pgbm25_english_stem_nostop"
TEXTSEARCH_CONFIG = "public.pgbm25_english_nostop"  # english stemmer, no stop words (FTS5)
ENGLISH_CONFIG = "english"  # pg_textsearch's documented setting

# ParadeDB tokenizers, written into CREATE INDEX. The primary splits the vault's
# identifiers as FTS5 does (checked on the server).
PARADEDB_PRIMARY = "pdb.simple('stemmer=english', 'ascii_folding=true')"
PARADEDB_STOP = ("pdb.simple('stemmer=english', 'ascii_folding=true', "
                 "'stopwords_language=english')")
PARADEDB_NOSTEM = "pdb.simple('ascii_folding=true')"
PARADEDB_WHITESPACE = "pdb.whitespace"  # over FTS5 tokens, which hold no spaces

HNSW_M, HNSW_EF_CONSTRUCTION = 16, 64  # pgvector's defaults, as the published HNSW rows
DIMENSIONS = 768  # bge-base
PARALLEL_PAR2 = 2  # the textsearch server's max_parallel_workers_per_gather

# Versions the design was checked against; the rows record what the running servers
# report, and a check compares the two.
PINNED = {"textsearch": {"server": "17.12", "pg_textsearch": "1.6.1", "vector": "1.0.0"},
          "paradedb": {"server": "17.12", "pg_search": "0.28.0", "vector": "0.8.7"}}
# Licences of the engines, for the table that describes them (scripts/fetch_next.sh).
LICENCES = {"pg_textsearch": "PostgreSQL", "pg_search": "AGPL-3.0", "sqlite": "public domain",
            "postgres": "PostgreSQL"}
SQLITE_VERSION = sqlite3.sqlite_version


@dataclass(frozen=True, eq=False)
class Query:
    """One question in every form a store may be sent: the question as written, the
    study's split words (`query_terms`), and FTS5's tokens of those words, with and
    without the English stop words. The forms are made once, so no store tokenises
    inside a timed query."""

    id: str
    text: str
    vector: np.ndarray
    terms: tuple[str, ...]
    fts5: tuple[str, ...]
    fts5_nostop: tuple[str, ...]


@dataclass(frozen=True)
class Ranking:
    """Chunk ids with the engine's score, best first, and how many zero-score rows a
    sequential plan returned that were dropped."""

    hits: tuple[tuple[int, float], ...]
    zero_dropped: int = 0

    @property
    def ids(self) -> list[int]:
        return [i for i, _ in self.hits]

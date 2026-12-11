"""The fixed settings of the embed_gap follow-up, each with its reason, and the table
of retrieval cells.

They were fixed by the design before any recall was measured. The header rule, the
LID neighbourhood and the perturbation grid could be tuned on the test questions, so
their primary values are fixed here and every alternative is reported in full.
"""

from __future__ import annotations

from dataclasses import dataclass

from lrr import stats

SLUG = "embed_gap"
SIZES = ("S", "L", "XL")  # the report's three sizes; the probe effect is published at XL
CHUNK = (256, 32)  # the published chunking; a change would confound every comparison
CHILD = (64, 16)  # copied into every row like lrr.run_retrieval does

# Embedders: the published one, the same model without the query instruction, and a
# model trained with a prefix on both sides. All three are entries of lrr.embed.EMBEDDERS.
EMBEDDER = "bge-base"
NOINST = "bge-base-noinst"
E5 = "e5-base"
E5_PASSAGE = "passage: "  # e5's passage prefix; lrr.embed adds only the query prefix
# lrr.embed._model keeps two models loaded, so cells run grouped in this order.
MODEL_ORDER = (EMBEDDER, NOINST, E5)

# Query variants: QI today (instruction), Q0 without it, QS shifted by the centroid
# difference (a diagnostic, never a method), EQ e5 with "query: ".
MODEL_OF = {"QI": EMBEDDER, "QS": EMBEDDER, "Q0": NOINST, "EQ": E5}
# Passage variants: P0 today, PH headed, PHm headed after the first chunk only, EP e5
# with "passage: ".
PASSAGE_MODEL = {"P0": EMBEDDER, "PH": EMBEDDER, "PHm": EMBEDDER, "EP": E5}

HEADER_SEP = " > "  # readable separator absent from every note title (checked at XL)
HEADER_GAP = "\n\n"  # a paragraph break between header and chunk
PRIMARY_HEADER = "PH"  # the report item asks for title and heading on passages

SEED = 20261209  # the probe's split seed and lrr.stats.SEED
FOREIGN_SEED = 20261212  # MuSiQue sample, disjoint from the published 20261209 and 20261210
PERTURB_SEED = 20261213  # random directions of the perturbed held-out kind
COST_SEED = 20261214  # chunk sample of the cost step
CHECK_SEED = 20261215  # chunks re-embedded by the cache check
PROBE_COUNT = 180  # equal to the published probe, so its hashes reproduce
MUSIQUE_COUNT = 150  # MuSiQue has 150 questions; the secondary probe holds out as many
BUILDS = 5  # the storage benchmark's count; the published probe used 3
PRIMARY_STORE = ("pgvector-hnsw", "ef40")  # quoted in the report sentence; one graph
PERTURB_GRID = (0.5, 0.75, 1.0, 1.5)  # spans question rc10 (geometry only, no recall seen)
PRIMARY_PERTURB = 1.0  # its median rc10 is the nearest to the questions'
MATCH_TOL = 0.02  # fixed by the review before any recall; under a tenth of question rc10 range
MIN_PAIRS = 60  # fewer matched pairs than this is "not testable"
EQUIV = 0.05  # equivalence margin, the report's tolerance for "found like"
TWIN = 0.95  # near-twin threshold from the review's count (51 of 180 held-out chunks)
RC_K = 10  # matches recall@10
LID_K = 100  # primary LID neighbourhood
LID_SWEEP = (20, 50, 100)  # reported in full, no selection
ZERO_DIST = 1e-6  # treat an exact duplicate as distance 0
COST_SAMPLE = 3440  # 10 percent of XL chunks
COST_ROUNDS = 5  # repository discipline of 5 rounds
CHECK_COUNT = 200  # chunks per variant and size re-embedded against the cache
MAX_WORDPIECE = 500  # below the tokenizer's 512 with room for special tokens
NOINST_MIN_COS = 0.99999  # Q0 through bge-base-noinst must equal bge-base without prefix
CACHE_MIN_COS = 0.9999  # a re-embedded chunk must agree with its cached vector
DRAWS = stats.DRAWS  # the repository's bootstrap size
REPRO_TOLERANCE = 1e-9  # numbers of a re-run may differ by float noise only
# The services the probe may run beside; each extra Postgres asks for 2 GB of the VM.
ALLOWED_SERVICES = ("postgres", "qdrant")
TABLE_PREFIX = "gap_"  # the prefix of this follow-up's tables and collections
# The storage benchmark's tables and collections (lrr.bench store names). The probe
# must leave them as it found them. Other follow-ups' tables share the servers and may
# change while the probe runs; their changes are printed, not counted as a failure.
PUBLISHED_RELATIONS = ("postgres/pgvector", "postgres/pgvector_hnsw",
                       "postgres/pgvector_hnsw_m32", "postgres/lexical", "qdrant/qdrant",
                       "qdrant/qdrant_hnsw", "qdrant/qdrant_hnsw_1seg")

# Every field of a published retrieval row except the ones that differ by run.
REPRO_FIELDS = ("corpus", "method", "embedder", "type", "subtype", "docs", "context_tokens",
                "mrr", "recall@1", "recall@3", "recall@5", "recall@10", "complete@1",
                "complete@3", "complete@5", "complete@10", "ndcg@1", "ndcg@3", "ndcg@5",
                "ndcg@10", "context_docs", "shown_recall@5", "shown_complete@5", "chunk",
                "child", "questions_sha", "pool_recall", "pool_chunks", "seed_recall",
                "linked_recall", "trace")
METHODS = ("dense", "hybrid_rerank", "graph_expand")
# The shifted questions (QS) use the test questions' own vectors, so their rows never
# carry a method name: `method` is None, `search` says what was done, and the raw file
# is named with this label in place of a method.
SHIFTED_SEARCH = "shifted_search"
SEARCH_TEXT = "exact dense search with the shifted question vector"


@dataclass(frozen=True)
class Cell:
    """One retrieval setting: the query and passage variants, which stages see the
    headed text (`vec`: the vectors only; `all`: vectors, keyword index, reranker and
    contexts), and where it runs."""

    name: str
    query: str
    passage: str
    arm: str
    sizes: tuple[str, ...]
    methods: tuple[str, ...]
    diagnostic: bool = False  # QS uses the test questions' vectors: never a method
    changes_model: bool = False  # e5 changes the model and the prefixes together


CELLS = (
    Cell("QI-P0", "QI", "P0", "vec", SIZES, METHODS),
    Cell("Q0-P0", "Q0", "P0", "vec", SIZES, METHODS),
    Cell("QI-PH", "QI", "PH", "vec", SIZES, METHODS),
    Cell("Q0-PH", "Q0", "PH", "vec", SIZES, METHODS),
    Cell("QI-PHm", "QI", "PHm", "vec", ("XL",), METHODS),
    Cell("QI-PH-all", "QI", "PH", "all", ("XL",), METHODS),
    Cell("QS-P0", "QS", "P0", "vec", ("XL",), ("dense",), diagnostic=True),
    Cell("QS-PH", "QS", "PH", "vec", ("XL",), ("dense",), diagnostic=True),
    Cell("E-QP", "EQ", "EP", "vec", SIZES, METHODS, changes_model=True),
)
CELL = {cell.name: cell for cell in CELLS}
BASELINE = "QI-P0"  # today's setting, re-run at this code

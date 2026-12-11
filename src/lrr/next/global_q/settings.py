"""The fixed settings of the global_q follow-up, each with its reason.

They were set from the follow-up's written design before any answer was scored and must
not change after a run: the hypotheses and the sentences built on them were stated
against these values.
"""

from __future__ import annotations

from lrr import llm, stats
from lrr.vault import build

SLUG = "global_q"
SEED = build.SEED  # the study's seed, also lrr.stats.SEED
assert SEED == stats.SEED
CORPORA = ("vault-S", "vault-L")  # vault-XL does not fit a 1M-token window
EMBEDDER = "bge-base"  # the embedder of the published retrieval rows
CHUNK = (256, 32)  # the published chunking (lrr.run_retrieval.CHUNK)

# Community detection. Modularity is the objective of GraphRAG's Leiden; networkx 3.7
# defaults to metric="cpm". Integer node labels in sorted title order make the
# partition independent of PYTHONHASHSEED, so no environment variable is needed.
LEIDEN = {"metric": "modularity", "resolution": 1.0, "seed": SEED}
LEVELS = ("C0", "C1")
LEVEL = "C1"  # primary; the GraphRAG paper reports sub-community levels as good or better

# Summaries. 600 tokens keeps the 30 small-vault summaries in 3 map batches.
SUMMARY_TARGET = 600
SWEEP_TARGETS = (300, 1200)  # vault-S, C1, set 0, repeat 0 only: length sensitivity
WORDS_PER_TOKEN = 0.75  # turns a token target into the word count the prompt states
SUMMARY_SETS = {"vault-S": 3, "vault-L": 1}  # set b serves repeat b on vault-S

# Map-reduce. One batch is about ten times the 801 tokens a single-shot arm shows.
MAP_BATCH_TOKENS = 8000
MAP_POINTS = 5  # with POINT_WORDS, at most about 400 tokens of points per batch
POINT_WORDS = 60
REDUCE_TOKENS = 90_000  # holds every point in the cost model, under the long-rate line
REDUCE_SENSITIVITY = 8_000  # the GraphRAG-like small reduce context, a re-reduce only
MAP_CONCURRENCY = 4  # map calls in flight per question
CHUNKS_PER_BATCH = 40  # 40 chunks of at most 256 tokens fill one 8,000-token batch

# Question concurrency: run_generation's default on vault-S; on vault-L one question
# slot sends at most 4 map calls of about 8,200 tokens, about 246,000 input tokens a
# minute at 8 s a call, hence the divisor.
CONCURRENCY_S = 6
CONCURRENCY_MAX = 6
TOKENS_PER_SLOT = 250_000
CONCURRENCY_NO_HEADER = 2
ITPM_HEADER = "anthropic-ratelimit-input-tokens-limit"

# Scoring. MATCH_F1 is the one setting that could be tuned on the answers, so the
# primary and the sweep are fixed now and all four are reported.
MATCH_F1 = 0.6
MATCH_MARGIN = 0.1
MATCH_SWEEP: tuple[str | float, ...] = ("exact", 0.5, 0.6, 0.8)
MAX_SET = 7  # with the cap min(MAX_SET, len(vocab) // 3), "list everything" scores <= 0.5
NI_MARGIN = 0.10  # non-inferiority margin of H2 and H3 on `primary`
DRAWS = stats.DRAWS  # bootstrap draws, seeded with lrr.stats.SEED

# Repeats: answers are not reproducible (lrr.llm), so S runs three times; L by cost.
REPEATS = {"vault-S": 3, "vault-L": 1}
PILOT_QUESTIONS = 4  # the first questions of RUN_ORDER, S, repeat 0, every primary arm

# Spend. One budget per stage; the two stages are separate commands.
STAGE_CAPS = {"vault-S": 4.00, "vault-L": 8.00}
TOTAL_CAP = 12.00

# Timing of community detection: one run takes 0.1 s on S and 0.9 s on L, so one run
# per round would mostly measure contention.
TIMING_ROUNDS = 5
RUNS_PER_ROUND = 5

GENERATOR = llm.GENERATOR  # the study's generator, API defaults
# lrr.judge.JUDGE, written out so that this module does not import ragas; a test checks
# that the two agree. Another vendor family, checked by lrr.prices.check_independent.
JUDGE = "gpt-5.4-nano"

# Questions run in this order, which alternates families and scopes, so a stop at the
# cap leaves a mixed slice.
RUN_ORDER = ("GC07", "GC02", "GD01", "GC09", "GC10", "GD02", "GC11", "GC05", "GD03", "GT01",
             "GC12", "GD04", "GC13", "GC01", "GD05", "GT02", "GC03", "GD06", "GT03", "GC04",
             "GC14", "GT04", "GC06", "GC08")
# The 12 fact families of the 18 corpus-wide questions: the bootstrap resamples them.
FAMILIES = {"GC01": "incidents", "GC02": "severity", "GC03": "follow_up", "GC04": "tier",
            "GC05": "at_risk", "GC06": "minutes", "GC07": "cause", "GC08": "detection",
            "GC09": "detection", "GC10": "option", "GC11": "rationale", "GC12": "language",
            "GC13": "vendor", "GC14": "option", "GT01": "cause", "GT02": "detection",
            "GT03": "rationale", "GT04": "option"}

# Arms. The six primary arms run in this order, so a stop at the cap cuts the most
# expensive and least central arm (gq_source_mr) on vault-L.
RAG_REF = "gq_rag_ref"
COMMUNITY = "gq_community_c1_t600"
LEVEL_VARIANT = "gq_community_c0_t600"
BM25_MR = "gq_bm25_mr"
SOURCE_MR = "gq_source_mr"
LONG = "long_context"
PRIMARY_ARMS = (RAG_REF, COMMUNITY, LONG, BM25_MR, LEVEL_VARIANT, SOURCE_MR)
SWEEP_ARMS = tuple(f"gq_community_c1_t{target}" for target in SWEEP_TARGETS)
REREDUCE_SUFFIX = "_rc8k"
# The six contrasts per size, as (a, b, hypothesis): a minus b.
CONTRASTS = ((COMMUNITY, RAG_REF, "H1a"), (COMMUNITY, BM25_MR, "H1b"),
             (LONG, COMMUNITY, "H2"), (SOURCE_MR, COMMUNITY, "H3"),
             (COMMUNITY, LEVEL_VARIANT, "level"), (LONG, RAG_REF, "long_vs_rag"))
NONINFERIORITY = ("H2", "H3")

# Errors that say the provider refused the request rather than the arm failing.
REJECTED_MARKERS = ("RateLimitError", "prompt is too long")

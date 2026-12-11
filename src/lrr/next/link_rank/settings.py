"""The fixed settings of the link_rank follow-up, each with its reason.

They were set from the design before any variant was scored and must not change after
a run: the decision rules in `decide.py` were stated in advance against these values.
"""

from __future__ import annotations

SLUG = "link_rank"
EMBEDDER = "bge-base"  # the embedder of the published graph_expand rows

# First stage, shared with graph_expand so that only the ranking differs.
SEEDS = 5  # graph_expand default; only ranking may differ
BUDGET = 80  # graph_expand default candidate budget
BACKLINKS = True  # the published registry entry follows links and backlinks

# Depths and contexts.
DEPTH = 10  # lrr.run_retrieval.run scores docs at the default depth 10
FULL_DEPTH = 10000  # the full note order over the pool, for answer ranks
K = 5  # contexts handed to the generator (lrr.run_retrieval.SHOWN_K)

# Link context.
MAX_SOURCES = 2  # covers 97 percent of non-seed pool notes on S whole
MAX_SENTENCE_WORDS = 40  # above the longest link sentence found on S; a guard only

# Reranker.
RERANK_BATCH = 16  # as lrr.embed.rerank
TOKEN_LIMIT = 512  # lrr.embed._reranker loads the cross-encoder with max_length=512

# Link bonus: primary setting and the sensitivity sweep, all reported, none selected.
TOP = 1  # the top-ranked note is the one the reranker is surest of
BETA = 1.0  # one standard deviation of the question's own pool of logits
SWEEP_TOP = (1, 3)
SWEEP_BETA = (0.5, 1.0, 2.0)
TOP_LINKS = max(SWEEP_TOP)  # top notes whose links a row records, for the offline sweep

# Decisions.
HARM_MARGIN = -0.06  # non-inferiority margin on not-alias recall@5 (from the design)
ALPHA = 0.05  # two-sided level of the exact sign test, as the report's 95 percent intervals
NULL_REPS = 1000  # replicates of the null churn simulation in the summary

# Timings: the defaults of lrr.retrieval.latency.
LATENCY_ROUNDS = 5
PER_TYPE = 15
SEED = 20261209  # lrr.retrieval.latency.SEED and lrr.stats.SEED

# Method names. The references are re-run at this code, never read from the
# published rows for a comparison.
REFERENCES = ("hybrid_rerank", "graph_expand")
VARIANTS = ("link_context", "link_bonus", "link_both")  # the three that carry claims
CONTROL = "link_title"  # the title-only control for link_context
METHODS = (*REFERENCES, "link_context", CONTROL, "link_bonus", "link_both")
# link_title is left out of the timings, a design decision.
LATENCY_METHODS = ("hybrid_rerank", "graph_expand", "link_context", "link_bonus",
                   "link_both")
ALIAS = "link-following/alias"
NOT_ALIAS = "not-alias"

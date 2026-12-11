"""Every setting of the real-vault follow-up, each with the reason it has this value.

They are fixed before any question exists, so that no setting can be tuned on the
results. The follow-up's written design gives the measurements behind them.
"""

from __future__ import annotations

from lrr import stats
from lrr.corpus import ROOT

SLUG = "real_vault"
CORPUS = "tasks-docs"
EMBEDDER = "bge-base"  # the embedder of the published headline runs

# The pinned, sparse checkout that scripts/fetch_next.sh makes. data/raw is not
# committed, so a drifted checkout would change every figure without a trace; the
# loader checks the commit and that nothing under docs was changed.
CHECKOUT = ROOT / "data" / "raw" / "obsidian-tasks"
DOCS_ROOT = CHECKOUT / "docs"
DOCS_COMMIT = "57b1fcb08b3261388c667c818e1e8009ff9931e9"

# .obsidian/publish.json lists _meta (Templater templates) as its only excluded folder.
EXCLUDED_FOLDERS = ("_meta",)
# Embeds of these are pictures or documents, not notes, so they are not links.
IMAGE_EXT = ("png", "jpg", "jpeg", "gif", "svg", "pdf")

# A drawable note has enough prose to ask about; the regex is fixed because `\w+`
# counts digits and underscores of code-like text (87 notes instead of 86).
MIN_PROSE_WORDS = 150
PROSE_WORD = r"[A-Za-z][A-Za-z'-]*"
INDEX_PREFIX = "About "  # section index pages list other pages and state few facts
RELEASE_FOLDER = "What is New"  # release notes restate other pages

# (type, subtype, slots, family). Thirty questions, a design decision: sixty cannot
# be drawn when no source note may serve two slots. The display-text (alias) family
# cannot be built on this vault, so its five slots went to link/hop before the draw.
PLAN: tuple[tuple[str, str, int, str], ...] = (
    ("factoid", "note/fact", 10, "factoid"),
    ("multi-hop", "link/hop", 12, "multi-hop"),
    ("link-following", "backlink/pages_linking", 4, "backlink"),
    ("cross-note", "folder/two_notes", 4, "cross-note"),
)
# The synthetic family each subtype copies, for the power table. "opaque" is the
# sensitivity mapping of link/hop: both reach their target only through a link.
MAPPING = {"note/fact": "factoid", "link/hop": "multi-hop",
           "backlink/pages_linking": "backlink", "folder/two_notes": "cross-note"}
SENSITIVITY = {"link/hop": "opaque"}
TWO_GROUP = ("link/hop", "folder/two_notes")
# Discarded slots are replaced scarcest type first, so that a factoid or cross-note
# replacement does not take the note a link replacement needs. Measured spares after
# the first draw: link/hop 4, backlink 2, cross-note 16, factoid 40.
REPLACE_ORDER = ("link/hop", "backlink/pages_linking", "folder/two_notes", "note/fact")
BACKLINK = "backlink/pages_linking"
BACKLINK_LINKERS = (2, 4)  # a target with 2 to 4 linking notes makes a short list answer

DRAW_SEED = stats.SEED  # the study's seed, 20261209
WRITERS = 3  # slot i goes to writer i % WRITERS, each a fresh model session

MAX_SHARED_RUN = 4  # longest run of question words copied from a note
DUPLICATE_WORDS = 30  # a shared passage this long marks a note the challenger reads first
MAX_QUOTE_WORDS = 40
MIN_QUOTE_WORDS = 3  # shorter quotes match almost anywhere
MATCH_F1 = 0.5  # token F1 at which two answers count as the same without a comparer
NOT_FOUND = "NOT_FOUND"
BASELINE_SETS = 3  # length-matched baseline sets of excess_overlap

# Retrieval conditions. The sweep exists because a note here has 11.2 chunks against
# 1.09 in vault-S, so an 80-chunk budget reaches far fewer notes.
CONDITIONS = ("primary", "nocode", "b160", "b320")
BUDGETS = {"b160": 160, "b320": 320}
NINE = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_p80", "parent_doc",
        "graph_expand", "graph_expand_outlinks", "graph_ppr")
SHOWN_K = 5

# Power: 400 simulated question sets, each with a 2,000-draw paired bootstrap. Rough
# by design; the floor and the detectable size are exact.
SIMS = 400
SIM_DRAWS = 2_000
POWER_N = (30, 60)
Z_SUM = 2.80159  # z_0.975 + z_0.8
REFERENCE_SOURCE = "vault-S"  # the synthetic vault closest in note count
PRIMARY_PAIRS = (("bm25", "dense"), ("graph_expand", "hybrid_rerank"))

# Question files: v1 after the model checks, v2 (primary) after pooled adjudication,
# 2k for the questions pooling left out, kept with their original groups.
QUESTION_FILES = {"1": "tasks_docs_v1.jsonl", "2": "tasks_docs.jsonl",
                  "2k": "tasks_docs_2k.jsonl"}
LOG_FILE = "tasks_docs_log.jsonl"
QUESTIONS_DIR = ROOT / "data" / "questions"
WORK_DIR = ROOT / "data" / "raw" / "real_vault"  # packets and replies, git-ignored
INDEX_DIR = ROOT / "data" / "cache" / "next" / "real_vault"

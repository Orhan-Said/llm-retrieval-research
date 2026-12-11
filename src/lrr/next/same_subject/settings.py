"""The fixed settings of the same_subject follow-up, each with its reason.

They were set from the design before any variant was built or scored and must not
change after a run: the decision rule in `decision.py` was stated in advance against
these values (margins, the two decision subsets, Holm over exactly two p-values).
"""

from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

from lrr.run_retrieval import CHILD, CHUNK, KS, SHOWN_K

SLUG = "same_subject"
SEED = 20261209  # the study's seed; every random stream below is salted from it

# Rows are scored exactly as the published ones.
__all__ = ["CHILD", "CHUNK", "KS", "SHOWN_K"]
EMBEDDER = "bge-base"  # the only embedder run at vault-L and vault-XL

# The nine published vault methods, in the order of lrr.run_retrieval.registry.
METHODS = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_p80", "parent_doc",
           "graph_expand", "graph_expand_outlinks", "graph_ppr")
# The sweep leaves out parent_doc, which saves the 130,176-chunk child embedding.
SWEEP_METHODS = tuple(m for m in METHODS if m != "parent_doc")

# Divisions per size. S is the five divisions the questions are about; L and XL are
# the published sizes. T is a trial size only (S plus two divisions, 112 eligible
# carriers), so that a trial builds, proves and embeds a small vault; it has no
# published vault of its own, so its variants are compared with vault-S.
S_DIVISIONS = 5
DIVISIONS = {"T": 7, "L": 40, "XL": 400}
PUBLISHED = {"L": "vault-L", "XL": "vault-XL"}
BASE = {"T": "vault-S", **PUBLISHED}  # the unchanged vault a variant is compared with
PUBLISHED_CORPORA = ("vault-S", "vault-L", "vault-XL")
S_CHUNKS = 430  # published vault-S chunk count, the denominator of a name's share

# Carriers. Incident notes are the answer and look-alike type of the opaque questions,
# project notes the start type of the questions that name a project, decision notes
# the evidence of latest_decision: an incident of another division naming Project
# Vluho would plant a look-alike, not measure rarity. Meeting and log notes stay,
# because without them XL has 18,170 notes, fewer than the 19,987 mentions planned.
ELIGIBLE = frozenset({"person", "log", "meeting", "component", "vendor", "team", "handbook",
                      "office", "division", "review"})
ANY = ELIGIBLE | {"incident", "decision", "project"}  # the carrier-type control
CARRIERS = {"eligible": ELIGIBLE, "any": ANY}

# Stems a template or pool sentence may share with a question: function words whose
# chunk df in published vault-L exceeds 50%. "team" passes that test and is left out
# as a content word; "was" (40.7%) does not pass it.
ALLOWED_STEMS = frozenset({"the", "a", "on", "in", "to", "for", "and", "by", "is"})

# The sentences that name a project; `{p}` is "Project X" (text) or "[[Project X]]"
# (link). Their stems shared with the questions are exactly {a, in, on, the, to}.
TEMPLATES = (
    "Jotted {p} on a sticky note.",
    "Bookmarked {p} to skim later.",
    "Heard {p} in the corridor chat.",
    "{p} surfaced in hallway chatter.",
    "Doodled {p} on the whiteboard.",
    "Scribbled {p} in a notebook.",
    "Pinned {p} on a corkboard.",
    "Overheard {p} near the kitchen.",
)
MODES = ("text", "link")

# Mention density: 1 keeps each name's small-vault share of chunks. The sweep is
# reported in full with no selection after the fact; None puts one mention in every
# eligible note.
DENSITY = Fraction(1)
SWEEP = (Fraction(1, 4), Fraction(1, 2), Fraction(1), None)

# Family "same" (asides).
ASIDE_FOLDER = "asides"  # sorts before every folder of the vault, stated in advance
SENTENCES_PER_PARAGRAPH = 5
ASIDE_DIGITS = 5  # "Aside 00001" to "Aside 31205"

# The invented project names of the no_such_entity questions.
GHOSTS = ("Quouquezin", "Vliotro", "Laebevourn", "Decathourn", "Hedrial")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
MIN_ANSWER = 3  # answer strings this long or longer may not appear in added text

# Words whose chunk df the df rows record besides the project codewords.
QUESTION_WORDS = ("project", "incident", "sev1", "sev2", "sev3", "related", "listed", "root",
                  "cause", "journal", "sync", "meeting", "asid")

# The decision rule of the design.
PRIMARY = "vault-mention-text-XL"
METHOD, BASELINE, METRIC = "graph_expand", "hybrid_rerank", "recall@5"
ALL, OPAQUE = "all", "link-following/opaque"
DECISION = (ALL, OPAQUE)
# Half the published vault-XL lead of graph_expand over hybrid_rerank (0.089 and
# 0.731), rounded to three decimals, fixed before any run.
MARGIN = {ALL: 0.045, OPAQUE: 0.365}
ALPHA = 0.05
SHARE_TOLERANCE = 0.02  # proof check 11: a name's share against its plan


class Variant(NamedTuple):
    label: str
    family: str  # "mention" (B, primary) or "same" (A, the intended design)
    carriers: str  # a key of CARRIERS; family "same" uses the eligible positions
    mode: str  # "text" or "link"
    size: str  # a key of DIVISIONS
    density: Fraction | None  # None: every eligible position carries a mention
    seed: int  # placement seed
    methods: tuple[str, ...]
    stage: str  # "primary", "sweep" or "trial"
    role: str


def _v(label: str, family: str, carriers: str, mode: str, size: str,
       density: Fraction | None, seed: int, stage: str, role: str) -> Variant:
    methods = SWEEP_METHODS if stage == "sweep" else METHODS
    return Variant(label, family, carriers, mode, size, density, seed, methods, stage, role)


ONE = Fraction(1)
VARIANTS: tuple[Variant, ...] = (
    _v("vault-mention-text-XL", "mention", "eligible", "text", "XL", ONE, 1, "primary",
       "primary"),
    _v("vault-mention-link-XL", "mention", "eligible", "link", "XL", ONE, 1, "primary",
       "graph effect"),
    _v("vault-mention-text-XL-s2", "mention", "eligible", "text", "XL", ONE, 2, "primary",
       "second placement"),
    _v("vault-mention-any-text-XL", "mention", "any", "text", "XL", ONE, 1, "primary",
       "carrier-type control"),
    _v("vault-mention-text-L", "mention", "eligible", "text", "L", ONE, 1, "primary",
       "secondary"),
    _v("vault-mention-link-L", "mention", "eligible", "link", "L", ONE, 1, "primary",
       "secondary"),
    _v("vault-same-text-XL", "same", "eligible", "text", "XL", ONE, 1, "primary",
       "intended design"),
    _v("vault-same-link-XL", "same", "eligible", "link", "XL", ONE, 1, "primary",
       "intended design"),
    _v("vault-same-text-L", "same", "eligible", "text", "L", ONE, 1, "primary",
       "intended design"),
    _v("vault-same-link-L", "same", "eligible", "link", "L", ONE, 1, "primary",
       "intended design"),
    _v("vault-mention-text-XL-d25", "mention", "eligible", "text", "XL", Fraction(1, 4), 1,
       "sweep", "sweep"),
    _v("vault-mention-text-XL-d50", "mention", "eligible", "text", "XL", Fraction(1, 2), 1,
       "sweep", "sweep"),
    _v("vault-mention-text-XL-dall", "mention", "eligible", "text", "XL", None, 1, "sweep",
       "sweep"),
    # Trial variants: small, never part of the full run.
    _v("vault-mention-text-T", "mention", "eligible", "text", "T", ONE, 1, "trial", "trial"),
    _v("vault-mention-link-T", "mention", "eligible", "link", "T", ONE, 1, "trial", "trial"),
    _v("vault-same-text-T", "same", "eligible", "text", "T", ONE, 1, "trial", "trial"),
)
BY_LABEL = {v.label: v for v in VARIANTS}
# The variants whose decision rows are written: the primary, the two branches of the
# design that qualify its wording, and the trial's own, which only a trial runs.
DECIDED = (("primary", PRIMARY), ("s2", "vault-mention-text-XL-s2"),
           ("any-carrier", "vault-mention-any-text-XL"), ("trial", "vault-mention-text-T"))
SWEEP_LABELS = ("vault-mention-text-XL-d25", "vault-mention-text-XL-d50", PRIMARY,
                "vault-mention-text-XL-dall")


def density_label(density: Fraction | None) -> float | str:
    """How a row records a density: a number, or "all" for every eligible note."""
    return "all" if density is None else float(density)


def salt(size: str, carriers: str, seed: int, purpose: str) -> str:
    """The seed string of one random stream. Mode and family are not in it, so text and
    link variants, and both families at one size, share placement and templates."""
    return f"{SEED}:{SLUG}:{size}:{carriers}:{seed}:{purpose}"

"""The retrieval tables of the follow-up, built with the published summary's own
functions on this follow-up's rows: per-method scores, method pairs within a corpus,
each method against itself on the vault it is compared with, and the change of
graph_expand's lead over hybrid_rerank. Only the two contrasts of the decision rule
carry role "decision"; everything else is descriptive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean

from lrr.next.same_subject.measures import row_measures
from lrr.next.same_subject.settings import (
    BASE,
    BASELINE,
    BY_LABEL,
    DECISION,
    EMBEDDER,
    MARGIN,
    METHOD,
    METRIC,
    PRIMARY,
)
from lrr.summary import Condition, condition_pairs, kinds_of, method_pairs, retrieval_table
from lrr.summary_checks import Runs
from lrr.summary_contrasts import contrast_pairs

VARIANT_FIELDS = ("family", "carriers", "mode", "size", "density", "seed")
MEASURES = ("carrier_top5", "same_name_top5", "carrier_pool", "start_seeded", "budget_cut")
DECIMALS = 6


def runs_of(rows: Sequence[dict]) -> Runs:
    """Rows by (corpus, embedder, method), each sorted by question id."""
    out: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        out.setdefault((row["corpus"], row["embedder"], row["method"]), []).append(row)
    return {key: sorted(part, key=lambda r: r["id"]) for key, part in out.items()}


def corpora_of(runs: Runs) -> list[str]:
    return list(dict.fromkeys(corpus for corpus, _, _ in runs))


def conditions_for(labels: Sequence[str]) -> tuple[tuple[Condition, Condition], ...]:
    """Each variant against the vault of its size and against vault-S, and the
    published L and XL against vault-S, for the corpora present."""
    present = set(labels)
    wanted: list[tuple[Condition, Condition]] = []
    for label in labels:
        bases = [BASE[BY_LABEL[label].size], "vault-S"] if label in BY_LABEL else (
            ["vault-S"] if label in ("vault-L", "vault-XL") else [])
        wanted += [((label, EMBEDDER), (b, EMBEDDER)) for b in bases if b in present]
    return tuple(dict.fromkeys(wanted))


def _means(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(mean(values), DECIMALS) if values else None


def retrieval_lines(runs: Runs, questions: Mapping[str, dict],
                    mentions: Mapping[str, Mapping[str, str]]) -> list[dict]:
    """`lrr.summary.retrieval_table` with the variant's settings and the means of the
    per-question measures of `measures.py` in each line."""
    measured = {key: [{**r, **row_measures(r, questions[r["id"]],
                                            mentions.get(key[0], {}))} for r in rows]
                for key, rows in runs.items()}
    out = []
    for line in retrieval_table(runs):
        key = (line["corpus"], line["embedder"], line["method"])
        part = [r for r in measured[key]
                if line["questions"] == "all" or line["questions"] in kinds_of(r)]
        first = part[0]
        out.append({**line, **{f: first.get(f) for f in VARIANT_FIELDS},
                    **{m: _means(part, m) for m in MEASURES}})
    return out


def _is_decision(row: Mapping) -> bool:
    return (row["corpus"] == PRIMARY and row["method"] == METHOD
            and row["baseline"] == BASELINE and row["metric"] == METRIC
            and row["questions"] in DECISION)


def pairs_lines(runs: Runs) -> list[dict]:
    """Every pair of `lrr.summary.pairs_for` within each corpus; the primary's lead is
    G(q) of the decision rule."""
    return [{**r, "role": "decision" if _is_decision(r) else "descriptive"}
            for r in method_pairs(runs)]


def conditions_lines(runs: Runs) -> list[dict]:
    rows = condition_pairs(runs, conditions_for(corpora_of(runs)))
    return [{**r, "role": "descriptive"} for r in rows]


def contrasts_lines(runs: Runs) -> list[dict]:
    """The lead of graph_expand over hybrid_rerank under each condition minus its lead
    on the vault compared with; the primary's two against vault-XL are the decision."""
    two = {key: rows for key, rows in runs.items() if key[2] in (METHOD, BASELINE)}
    out = []
    for row in contrast_pairs(two, conditions_for(corpora_of(runs))):
        decision = (_is_decision(row)
                    and row["base_corpus"] == BASE[BY_LABEL[PRIMARY].size])
        out.append({**row, "role": "decision" if decision else "descriptive",
                    "margin": MARGIN[row["questions"]] if decision else None})
    return out


def with_holm(contrasts: Sequence[dict], decisions: Sequence[Mapping]) -> list[dict]:
    """The decision contrasts with the Holm-adjusted p of the decision rows."""
    adjusted = {d["questions"]: d["p_holm"] for d in decisions if d["label"] == PRIMARY}
    return [{**r, "p_holm": adjusted.get(r["questions"]) if r["role"] == "decision" else None}
            for r in contrasts]

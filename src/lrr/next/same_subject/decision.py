"""The decision rule of the design, fixed before any run.

For each decision subset q: C(q), the change of graph_expand's lead over hybrid_rerank
against the published vault of the same size, with a Holm-adjusted p over exactly the
two decision contrasts of a variant; and G(q), whether the lead on the grown vault is
measurable at all. Every other comparison of this follow-up is descriptive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lrr.next.common import holm
from lrr.next.same_subject.settings import (
    ALPHA,
    BASE,
    BASELINE,
    BY_LABEL,
    DECIDED,
    DECISION,
    EMBEDDER,
    MARGIN,
    METHOD,
    METRIC,
)


def change(row: Mapping, p_holm: float, margin: float) -> str:
    """C(q) from a contrast row (diff, low, high) and its Holm-adjusted p."""
    if row["high"] < 0 and p_holm < ALPHA:
        return "shrinks"
    if row["low"] > 0 and p_holm < ALPHA:
        return "grows"
    if -margin < row["low"] and row["high"] < margin:
        return "within margin"
    return "inconclusive"


def lead_state(row: Mapping) -> str:
    """G(q) from a pairs row: is the lead on the grown vault measurable."""
    if row["low"] > 0:
        return "ahead"
    if row["high"] < 0:
        return "behind"
    return "not measurable"


def _find(rows: Sequence[Mapping], **wanted: str) -> Mapping | None:
    found = [r for r in rows if all(r.get(k) == v for k, v in wanted.items())]
    if len(found) > 1:
        raise ValueError(f"more than one row for {wanted}")
    return found[0] if found else None


def contrast_row(contrasts: Sequence[Mapping], label: str, questions: str) -> Mapping | None:
    return _find(contrasts, method=METHOD, baseline=BASELINE, corpus=label, embedder=EMBEDDER,
                 base_corpus=BASE[BY_LABEL[label].size], questions=questions, metric=METRIC)


def pairs_row(pairs: Sequence[Mapping], label: str, questions: str) -> Mapping | None:
    return _find(pairs, method=METHOD, baseline=BASELINE, corpus=label, embedder=EMBEDDER,
                 questions=questions, metric=METRIC)


def decide(contrasts: Sequence[Mapping], pairs: Sequence[Mapping]) -> list[dict]:
    """One row per decided variant and decision subset. A variant without both decision
    contrasts (not run, or a trial without opaque questions) gets no row."""
    out = []
    for role, label in DECIDED:
        found = [(q, contrast_row(contrasts, label, q), pairs_row(pairs, label, q))
                 for q in DECISION]
        if any(c is None or p is None for _, c, p in found):
            continue
        pairs_of = [(q, c, p) for q, c, p in found if c is not None and p is not None]
        adjusted = holm([float(c["p"]) for _, c, _ in pairs_of])
        for (q, c, p), p_holm in zip(pairs_of, adjusted, strict=True):
            out.append({"role": role, "label": label, "questions": q, "n": c["n"],
                        "lead_diff": p["diff"], "lead_low": p["low"], "lead_high": p["high"],
                        "lead_state": lead_state(p), "change_diff": c["diff"],
                        "change_low": c["low"], "change_high": c["high"], "p": c["p"],
                        "p_holm": p_holm, "margin": MARGIN[q],
                        "change": change(c, p_holm, MARGIN[q]),
                        "code": c["code"], "commit": c["commit"]})
    return out

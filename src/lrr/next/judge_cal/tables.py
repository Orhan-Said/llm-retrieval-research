"""The agreement table: every rater against the person, per part, in the primary
setting and every sensitivity variant, one row each.

A rater is a judge model (binary at a score cut, or three levels), exact match
(binary, on replies with an ANSWER line in the primary setting), or the person's own
retest. A part is `paired` (the census both judges graded), `wide` (the stratified
draw) or `all` (both, every arm weighted equally). A rater gets rows for a part only
when it scored answers in every arm of that part, so the second judge, which graded
three arms, gets the paired part alone. Shares of an unweighted part are Wilson
intervals over per-question means; the arm-weighted part uses a question bootstrap of
the weighted share. Kappa intervals and the lean resample questions too.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from lrr import stats

from . import agreement as ag
from .frame import judge_level, judge_yes
from .settings import DECIMALS, JUDGE_FROM, LEVELS, PERSON_CORRECT, SWEEP_FROM, SWEEP_PERSON

EM = "exact_match"
PARTS = ("paired", "wide", "all")
COLUMNS = ("sheet", "grader", "rater", "rater_kind", "part", "weighting", "variant", "scale",
           "judge_from", "person_correct", "primary", "n", "distinct_texts", "questions",
           "arms", "excluded_cannot_judge", "rater_missing", "agree", "agree_low",
           "agree_high", "agree_method", "kappa", "kappa_low", "kappa_high",
           "undefined_draws", "weighted_kappa", "weighted_low", "weighted_high",
           "person_yes", "rater_yes", "lenient", "strict", "lean", "lean_low", "lean_high",
           "lean_p")
Keep = Callable[[dict], bool]


@dataclass(frozen=True)
class Variant:
    name: str
    scale: str = "binary"
    judge_from: float | None = JUDGE_FROM
    person_correct: str = PERSON_CORRECT
    keep: Keep = lambda _row: True
    parsed_only: bool = False


def _flagged_dropped(row: dict) -> bool:
    return not row["reference_flag"]


def _single_sentence(row: dict) -> bool:
    return row["reference_sentences"] == 1


def _no_not_found(row: dict) -> bool:
    return row["abstained"] != 1.0


def judge_variants() -> list[Variant]:
    cuts = [Variant("cut", judge_from=cut, person_correct=person)
            for cut in SWEEP_FROM for person in SWEEP_PERSON
            if (cut, person) != (JUDGE_FROM, PERSON_CORRECT)]
    return [Variant("primary"), *cuts, Variant("flagged_dropped", keep=_flagged_dropped),
            Variant("three_level", scale="three_level", judge_from=None, person_correct=""),
            Variant("single_sentence", keep=_single_sentence),
            Variant("no_not_found", keep=_no_not_found)]


def em_variants() -> list[Variant]:
    other = [p for p in SWEEP_PERSON if p != PERSON_CORRECT]
    return [Variant("primary", judge_from=None, parsed_only=True),
            *[Variant("cut", judge_from=None, person_correct=p, parsed_only=True)
              for p in other],
            Variant("flagged_dropped", judge_from=None, keep=_flagged_dropped,
                    parsed_only=True),
            Variant("single_sentence", judge_from=None, keep=_single_sentence,
                    parsed_only=True),
            Variant("no_not_found", judge_from=None, keep=_no_not_found, parsed_only=True),
            Variant("with_unparsed", judge_from=None)]


def rounded(value: object) -> object:
    return round(value, DECIMALS) if isinstance(value, float) else value


def person_yes(label: str, person_correct: str) -> bool:
    return label == "full" or (person_correct == "full_or_partial" and label == "partial")


def rater_value(row: dict, rater: str) -> float | None:
    return row["em"] if rater == EM else row["judges"].get(rater)


def scored(row: dict, rater: str) -> float:
    """The rater's value on a row kept by `usable`, which has one."""
    value = rater_value(row, rater)
    if value is None:
        raise ValueError(f"{rater} has no value on {row['answer']}; filter with usable()")
    return value


def in_part(rows: Sequence[dict], part: str) -> list[dict]:
    return [r for r in rows if part == "all" or r["part"] == part]


def covers(rows: Sequence[dict], rater: str, part: str) -> bool:
    """The rater scored some answer in every arm of the part."""
    chosen = in_part(rows, part)
    arms = {r["arm"] for r in chosen}
    scored = {r["arm"] for r in chosen if rater_value(r, rater) is not None}
    return bool(arms) and arms == scored


def usable(rows: Sequence[dict], rater: str) -> tuple[list[dict], int, int]:
    """Rows a rater can be compared on, and the two exclusion counts: the person could
    not judge, or the rater has no value."""
    cannot = [r for r in rows if r["label"] == "cannot_judge"]
    graded = [r for r in rows if r["label"] != "cannot_judge"]
    kept = [r for r in graded if rater_value(r, rater) is not None]
    return kept, len(cannot), len(graded) - len(kept)


def _share(ids: list[str], values: list[float], weights: list[float] | None) -> dict:
    if weights is None:
        cell = stats.interval(ag.question_values(ids, values))
        return {"agree": cell.mean, "agree_low": cell.low, "agree_high": cell.high,
                "agree_method": "wilson"}
    share, low, high, _ = ag.cluster_ratio(
        ids, [w * x for w, x in zip(weights, values, strict=True)], weights)
    return {"agree": share, "agree_low": low, "agree_high": high,
            "agree_method": "cluster_bootstrap"}


def _kappa(ids: list[str], person: list[int], rater: list[int], k: int,
           weights: list[float] | None, weighted: bool) -> tuple:
    value = ag.kappa(ag.confusion(person, rater, k, weights), weighted)
    low, high, undefined = ag.cluster_kappa(ids, person, rater, k, weights, weighted)
    return value, low, high, undefined


def compare(rows: list[dict], person: list[int], rater: list[int], k: int,
            weighted_part: bool) -> dict:
    """Agreement, kappa and, for two labels, the lean of one rater on these rows."""
    ids = [r["id"] for r in rows]
    weights = ag.arm_weights([r["arm"] for r in rows]) if weighted_part else None
    out = _share(ids, [float(p == q) for p, q in zip(person, rater, strict=True)], weights)
    kappa, low, high, undefined = _kappa(ids, person, rater, k, weights, False)
    out |= {"kappa": kappa, "kappa_low": low, "kappa_high": high, "undefined_draws": undefined}
    if k == 2:
        return out | ag.lean(ids, [p == 1 for p in person], [q == 1 for q in rater], weights)
    weighted, w_low, w_high, _ = _kappa(ids, person, rater, k, weights, True)
    return out | {"weighted_kappa": weighted, "weighted_low": w_low, "weighted_high": w_high}


def _labels(rows: list[dict], rater: str, variant: Variant) -> tuple[list[int], list[int]]:
    if variant.scale == "three_level":
        person = [LEVELS.index(r["label"]) for r in rows]
        return person, [LEVELS.index(judge_level(scored(r, rater))) for r in rows]
    person = [int(person_yes(r["label"], variant.person_correct)) for r in rows]
    if rater == EM:
        return person, [int(r["em"] == 1.0) for r in rows]
    cut = variant.judge_from
    if cut is None:
        raise ValueError(f"variant {variant.name}: a binary judge row needs a score cut")
    return person, [int(judge_yes(scored(r, rater), cut)) for r in rows]


def agreement_row(rows: Sequence[dict], rater: str, part: str, variant: Variant) -> dict:
    chosen = [r for r in in_part(rows, part) if variant.keep(r)
              and (not variant.parsed_only or r["seen"] == "answer")]
    kept, cannot, missing = usable(chosen, rater)
    row: dict = dict.fromkeys(COLUMNS) | {
        "rater": rater, "rater_kind": "exact_match" if rater == EM else "judge", "part": part,
        "weighting": "arm_equal" if part == "all" else "none", "variant": variant.name,
        "scale": variant.scale, "judge_from": variant.judge_from,
        "person_correct": variant.person_correct or None,
        "primary": variant.name == "primary", "n": len(kept),
        "distinct_texts": len({r["item"] for r in kept}),
        "questions": len({r["id"] for r in kept}), "arms": len({r["arm"] for r in kept}),
        "excluded_cannot_judge": cannot, "rater_missing": missing}
    if not kept:
        return row
    person, rater_labels = _labels(kept, rater, variant)
    k = 3 if variant.scale == "three_level" else 2
    return row | compare(kept, person, rater_labels, k, part == "all")


def judges_of(rows: Sequence[dict]) -> list[str]:
    return sorted({j for r in rows for j, v in r["judges"].items() if v is not None})


def rater_parts(rows: Sequence[dict]) -> list[tuple[str, str]]:
    """Every (rater, part) the tables report: judges, then exact match."""
    return [(rater, part) for rater in (*judges_of(rows), EM) for part in PARTS
            if covers(rows, rater, part)]


def agreement_table(rows: Sequence[dict], sheet: str, grader: str) -> list[dict]:
    out = []
    for rater, part in rater_parts(rows):
        for variant in (em_variants() if rater == EM else judge_variants()):
            out.append(agreement_row(rows, rater, part, variant))
    return [{k: rounded(v) for k, v in (r | {"sheet": sheet, "grader": grader}).items()}
            for r in out]


def retest_rows(first: Sequence[dict], retest: Sequence[dict], sheet: str,
                grader: str) -> list[dict]:
    """The person against their own earlier labels, one decision per retest item."""
    earlier = {r["answer"]: r["label"] for r in first}
    items: dict[str, dict] = {}
    for r in retest:
        items.setdefault(r["item"], {**r, "first": earlier.get(r["answer"])})
    every = list(items.values())
    kept = [r for r in every if "cannot_judge" not in (r["label"], r["first"])
            and r["first"] is not None]
    out = []
    for scale in ("binary", "three_level"):
        row: dict = dict.fromkeys(COLUMNS) | {
            "sheet": sheet, "grader": grader, "rater": "retest", "rater_kind": "retest",
            "part": "retest", "weighting": "none",
            "variant": "primary" if scale == "binary" else "three_level", "scale": scale,
            "person_correct": PERSON_CORRECT if scale == "binary" else None,
            "primary": scale == "binary", "n": len(kept), "distinct_texts": len(kept),
            "questions": len({r["id"] for r in kept}), "arms": len({r["arm"] for r in kept}),
            "excluded_cannot_judge": len(every) - len(kept), "rater_missing": 0}
        if kept:
            if scale == "binary":
                first_labels = [int(person_yes(r["first"], PERSON_CORRECT)) for r in kept]
                again = [int(person_yes(r["label"], PERSON_CORRECT)) for r in kept]
                row |= compare(kept, first_labels, again, 2, False)
            else:
                row |= compare(kept, [LEVELS.index(r["first"]) for r in kept],
                               [LEVELS.index(r["label"]) for r in kept], 3, False)
        out.append({k: rounded(v) for k, v in row.items()})
    return out

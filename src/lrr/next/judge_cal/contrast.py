"""The confusion and contrast tables of the calibration, primary setting only.

Confusion: answer-level counts of the person's and each rater's binary verdict, over
the part and broken out by arm and by question type, for reading only.

Contrast: the paired comparisons the report's sentences rest on. `agree_diff` and
`kappa_diff` compare two judges with the person as the reference on the answers both
scored; `mean_diff` is a judge's mean score minus the person's mean level (full 1,
partial 0.5, wrong 0); `sides_with_judge` is, among parsed answers where a judge and
exact match disagree, the share where the person sided with the judge.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

from lrr import stats

from . import agreement as ag
from .frame import judge_yes
from .settings import JUDGE_FROM, PERSON_CORRECT, PERSON_SCORE, PRIMARY_JUDGE
from .tables import EM, in_part, judges_of, person_yes, rater_parts, rounded, scored, usable

VERDICT = ("not_correct", "correct")


def _rater_yes(row: dict, rater: str) -> bool:
    return row["em"] == 1.0 if rater == EM else judge_yes(scored(row, rater), JUDGE_FROM)


def _primary_rows(rows: Sequence[dict], rater: str, part: str) -> list[dict]:
    chosen = [r for r in in_part(rows, part) if rater != EM or r["seen"] == "answer"]
    return usable(chosen, rater)[0]


def confusion_table(rows: Sequence[dict], sheet: str, grader: str) -> list[dict]:
    out = []
    for rater, part in rater_parts(rows):
        kept = _primary_rows(rows, rater, part)
        groups = [("all", "all", kept)]
        for by in ("arm", "type"):
            for name in sorted({r[by] for r in kept}):
                groups.append((by, name, [r for r in kept if r[by] == name]))
        for by, name, members in groups:
            for person in VERDICT:
                for verdict in VERDICT:
                    count = sum(VERDICT[person_yes(r["label"], PERSON_CORRECT)] == person
                                and VERDICT[_rater_yes(r, rater)] == verdict for r in members)
                    out.append({"sheet": sheet, "grader": grader, "rater": rater,
                                "part": part, "scale": "binary", "by": by, "group": name,
                                "person_label": person, "rater_label": verdict,
                                "count": count})
    return out


def _row(sheet: str, grader: str, part: str, metric: str, a: str, b: str, kept: list[dict],
         values: dict) -> dict:
    return {k: rounded(v) for k, v in {
        "sheet": sheet, "grader": grader, "part": part,
        "weighting": "arm_equal" if part == "all" else "none", "metric": metric,
        "rater_a": a, "rater_b": b, "n": len(kept), "questions": len({r["id"] for r in kept}),
        "value": None, "low": None, "high": None, "p": None, "undefined_draws": None,
        **values}.items()}


def _judge_pair(rows: Sequence[dict], a: str, b: str, sheet: str, grader: str) -> list[dict]:
    kept = [r for r in usable(in_part(rows, "paired"), a)[0]
            if r["judges"].get(b) is not None]
    if not kept:
        return []
    ids = [r["id"] for r in kept]
    person = [int(person_yes(r["label"], PERSON_CORRECT)) for r in kept]
    first = [int(_rater_yes(r, a)) for r in kept]
    second = [int(_rater_yes(r, b)) for r in kept]
    agree_a = ag.question_values(ids, [float(p == q) for p, q in zip(person, first,
                                                                      strict=True)])
    agree_b = ag.question_values(ids, [float(p == q) for p, q in zip(person, second,
                                                                      strict=True)])
    diff = stats.paired_diff(agree_a, agree_b)
    kappa = ag.paired_kappa_diff(ids, person, first, second, 2)
    return [_row(sheet, grader, "paired", "agree_diff", a, b, kept,
                 {"value": diff["diff"], "low": diff["low"], "high": diff["high"],
                  "p": diff["p"]}),
            _row(sheet, grader, "paired", "kappa_diff", a, b, kept, kappa)]


def _mean_diff(rows: Sequence[dict], judge: str, part: str, sheet: str,
               grader: str) -> dict:
    kept = usable(in_part(rows, part), judge)[0]
    ids = [r["id"] for r in kept]
    weights = ag.arm_weights([r["arm"] for r in kept]) if part == "all" else None
    diff = stats.paired_diff(ag.question_values(ids, [scored(r, judge) for r in kept], weights),
                             ag.question_values(ids, [PERSON_SCORE[r["label"]] for r in kept],
                                                weights))
    return _row(sheet, grader, part, "mean_diff", judge, "person", kept,
                {"value": diff["diff"], "low": diff["low"], "high": diff["high"],
                 "p": diff["p"]})


def _sides(rows: Sequence[dict], judge: str, part: str, sheet: str, grader: str) -> dict:
    kept = [r for r in usable(in_part(rows, part), judge)[0] if r["seen"] == "answer"]
    weights = ag.arm_weights([r["arm"] for r in kept]) if part == "all" else None
    found = ag.sides_with_judge([r["id"] for r in kept],
                                [person_yes(r["label"], PERSON_CORRECT) for r in kept],
                                [_rater_yes(r, judge) for r in kept],
                                [r["em"] == 1.0 for r in kept], weights)
    disagreeing = [r for r in kept if _rater_yes(r, judge) != (r["em"] == 1.0)]
    return _row(sheet, grader, part, "sides_with_judge", judge, EM, disagreeing,
                {"value": found["value"], "low": found["low"], "high": found["high"]})


def contrast_table(rows: Sequence[dict], sheet: str, grader: str) -> list[dict]:
    judges = judges_of(rows)
    parts = rater_parts(rows)
    out = [row for a, b in combinations(judges, 2)
           for row in _judge_pair(rows, a, b, sheet, grader)]
    out += [_mean_diff(rows, judge, part, sheet, grader) for judge, part in parts
            if judge != EM]
    out += [_sides(rows, judge, "paired", sheet, grader) for judge in judges
            if (judge, "paired") in parts]
    if (PRIMARY_JUDGE, "all") in parts:
        out.append(_sides(rows, PRIMARY_JUDGE, "all", sheet, grader))
    return out

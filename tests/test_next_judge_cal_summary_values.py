"""Values of the calibration tables that the plain toy cannot tell apart: the
arm-weighted part when its arms differ in size, every sensitivity variant when the
judge gives 0.5 and 0.75 and the person says partial, the primary judge's
sides_with_judge row on part `all`, and the one sheet the statistics are reported for.
Every literal below was worked out by hand from the toy's scores and labels; the
comments carry the working."""

import json

import pytest
from next_judge_cal_toy import QUESTIONS, V1, export, write_toy

from lrr.next import common
from lrr.next.judge_cal import contrast as ct
from lrr.next.judge_cal import ingest as ig
from lrr.next.judge_cal import sample as sp
from lrr.next.judge_cal import settings
from lrr.next.judge_cal import summary as sm

BASE = {**V1, "at": "2026-12-09T10:00:00+00:00", "load1": 0.5}
# As in test_next_judge_cal_summary: judge-x disagrees with the person on pa TQ06
# (lenient) and pb TQ05 (strict) of the paired part, and the wide arms are all
# scored 0.75 (correct at the published cut) and graded full.
SCORES = {("pa", "TQ06", "judge-x"): 1.0, ("pb", "TQ05", "judge-x"): 0.0,
          ("pb", "TQ06", "judge-x"): 0.0, ("pa", "TQ08", "judge-x"): 0.0,
          ("pb", "TQ08", "judge-x"): 0.0}
WRONG = {("pa", "TQ06"), ("pb", "TQ06"), ("pa", "TQ08"), ("pb", "TQ08")}
# One wide answer the person could not judge, so arm wb holds 4 answers of part
# `all` and the others 5; and one wide answer the person found wrong.
UNEVEN = {("wb", "TQ05"): "cannot_judge", ("wb", "TQ01"): "wrong"}


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "out" / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "out" / "summary")
    monkeypatch.setattr(common, "REPO_RESULTS", tmp_path / "repository" / "results")
    return tmp_path


def build(folder, scores=SCORES, texts=None, limit=5, base=BASE, new_sheet=False):
    generation, judge = write_toy(folder, scores, texts)
    built = sp.build_first(generation, judge, QUESTIONS, limit=limit, base=base,
                           new_sheet=new_sheet)
    assert built is not None
    return common.read_rows(settings.SLUG, f"sheet/{built['sheet']}__key"), judge


def grade(folder, key, judge, changes=None, flagged=frozenset(), grader="g1"):
    labels = {(r["arm"], r["id"]): ("wrong" if (r["arm"], r["id"]) in WRONG else "full")
              for r in key} | (changes or {})
    path = folder / f"{key[0]['sheet']}_{grader}.json"
    path.write_text(json.dumps(export(key, labels, flagged=flagged)))
    ig.ingest(path, grader, judge_dir=judge, base=BASE)


def one(rows, **match):
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(found) == 1, (match, len(found))
    return found[0]


def test_the_arm_weighted_part_weights_a_short_arm_more(out):
    key, judge = build(out)
    grade(out, key, judge, UNEVEN)
    row = one(sm.run(judge, base=BASE)["agreement"], rater="judge-x", part="all",
              primary=True)
    # 24 answers: pa, pb, wa and wc 5 each at weight 1/(5*5) = 0.04, wb 4 at 1/(5*4)
    # = 0.05. They disagree on pa TQ06 and wb TQ01 (judge yes, person no: 0.04 + 0.05)
    # and pb TQ05 (judge no, person yes: 0.04), so agree = 1 - 0.13. Unweighted it
    # would be 21 / 24 = 0.875.
    assert (row["n"], row["arms"], row["questions"], row["excluded_cannot_judge"]) == (
        24, 5, 5, 1)
    assert row["agree"] == 0.87
    # Weighted cells: no/no 3 * 0.04 = 0.12 (pb TQ06, pa TQ08, pb TQ08), no/yes 0.09,
    # yes/no 0.04, yes/yes 0.75. Person yes 0.79, rater yes 0.84, so chance agreement
    # is 0.21 * 0.16 + 0.79 * 0.84 = 0.6972 and kappa (0.87 - 0.6972) / 0.3028.
    assert row["kappa"] == 0.570674
    assert (row["person_yes"], row["rater_yes"], row["lean"]) == (0.79, 0.84, 0.05)
    assert (row["lenient"], row["strict"]) == (2, 1)


def test_the_primary_judge_sides_with_the_person_on_part_all(out, monkeypatch):
    monkeypatch.setattr(ct, "PRIMARY_JUDGE", "judge-x")
    key, judge = build(out)
    grade(out, key, judge, UNEVEN)
    contrast = sm.run(judge, base=BASE)["contrast"]
    row = one(contrast, metric="sides_with_judge", part="all", rater_a="judge-x")
    # Parsed answers judge-x scored and the person judged: pa 5, pb 4 (TQ04 has no
    # ANSWER line), wa 5, wb 4, wc 5, weights 1/25, 1/20, 1/25, 1/20, 1/25. Exact
    # match is 1 on every pa answer, on pb TQ06 and on the wide TQ04 and TQ06 (a date
    # and a number are read out of the text), 0 elsewhere. Judge and exact match
    # disagree on pa TQ08 (0.04), pb TQ01 and TQ06 (0.1), TQ01, TQ05 and TQ08 of wa
    # and wc (0.24), and TQ01 and TQ08 of wb (0.1): 11 answers, 0.48 in all. The
    # person sides with the judge on all of them but wb TQ01 (0.05). Unweighted it
    # would be 10 / 11.
    assert (row["n"], row["rater_b"], row["weighting"]) == (11, "exact_match", "arm_equal")
    assert row["value"] == round(0.43 / 0.48, 6) == 0.895833


def test_the_judge_pair_contrasts_on_the_paired_part(out):
    key, judge = build(out)
    grade(out, key, judge)
    contrast = sm.run(judge, base=BASE)["contrast"]
    agree = one(contrast, metric="agree_diff", rater_a="judge-x", rater_b="judge-y")
    kappa = one(contrast, metric="kappa_diff", rater_a="judge-x", rater_b="judge-y")
    # judge-y scores every paired answer 1.0 but pa TQ06 (0.0): per question it
    # agrees 1, 1, 1, 0.5, 0 (TQ01, TQ04, TQ05, TQ06, TQ08), 0.7 against judge-x's 0.8.
    # Its kappa: cells yes/yes 6, no/yes 3, no/no 1, so (0.7 - 0.58) / 0.42 = 2/7,
    # against 7/12 for judge-x.
    assert (agree["n"], agree["questions"], agree["value"]) == (10, 5, 0.1)
    assert (agree["low"], agree["high"]) == (-0.3, 0.6)
    assert kappa["value"] == round(7 / 12 - 2 / 7, 6) == 0.297619


# Judge-x scores and person labels on the paired part (pa and pb, TQ01 TQ04 TQ05 TQ06
# TQ08) for the variant test, after these changes to the toy:
#   pa: 1.0 full | 0.0 wrong (NOT_FOUND) | 0.5 full | 1.0 wrong | 0.0 wrong
#   pb: 0.5 partial | 1.0 full (no ANSWER line) | 0.0 full | 0.75 wrong | 0.0 wrong
# and the TQ08 card is flagged.
VARIED = SCORES | {("pb", "TQ01", "judge-x"): 0.5, ("pa", "TQ05", "judge-x"): 0.5,
                   ("pb", "TQ06", "judge-x"): 0.75, ("pa", "TQ04", "judge-x"): 0.0}
VARIED_LABELS = {("pb", "TQ01"): "partial", ("pa", "TQ04"): "wrong"}


def test_every_variant_of_the_judge_reads_its_own_setting(out):
    key, judge = build(out, VARIED, texts={("pa", "TQ04"): "NOT_FOUND"})
    grade(out, key, judge, VARIED_LABELS, flagged=frozenset({"TQ08"}))
    rows = [r for r in sm.run(judge, base=BASE)["agreement"]
            if r["rater"] == "judge-x" and r["part"] == "paired"]

    def at(cut, person):
        return one(rows, variant="cut" if (cut, person) != (0.75, "full") else "primary",
                   judge_from=cut, person_correct=person)

    # Per question agreement (TQ01, TQ04, TQ05, TQ06, TQ08), averaged over questions.
    expected = {(0.75, "full"): 0.6,             # 1, 1, 0, 0, 1
                (0.75, "full_or_partial"): 0.5,  # 0.5, 1, 0, 0, 1
                (0.5, "full"): 0.6,              # 0.5, 1, 0.5, 0, 1
                (0.5, "full_or_partial"): 0.7,   # 1, 1, 0.5, 0, 1
                (1.0, "full"): 0.7,              # 1, 1, 0, 0.5, 1
                (1.0, "full_or_partial"): 0.6}   # 0.5, 1, 0, 0.5, 1
    assert {cell: at(*cell)["agree"] for cell in expected} == expected
    assert {at(*cell)["n"] for cell in expected} == {10}
    # Primary: person yes on 4, judge yes on 4, 2 of them shared: (0.6 - 0.52) / 0.48.
    primary = at(0.75, "full")
    assert (primary["kappa"], primary["lenient"], primary["strict"]) == (0.166667, 2, 2)
    # The flagged TQ08 card, the NOT_FOUND answer pa TQ04, and the multi-hop TQ04
    # with its two-sentence reference each leave the rows they name.
    flagged = one(rows, variant="flagged_dropped")
    assert (flagged["n"], flagged["agree"]) == (8, 0.5)  # 1, 1, 0, 0
    found = one(rows, variant="no_not_found")
    assert (found["n"], found["questions"], found["agree"]) == (9, 5, 0.6)
    single = one(rows, variant="single_sentence")
    assert (single["n"], single["agree"]) == (8, 0.5)  # 1, 0, 0, 1
    # Three levels, person by row and judge by column (wrong, partial, full):
    # [[3, 0, 2], [0, 1, 0], [1, 1, 2]]. Plain kappa (0.6 - 0.38) / 0.62; linearly
    # weighted (0.65 - 0.51) / 0.49.
    three = one(rows, variant="three_level")
    assert (three["agree"], three["kappa"], three["weighted_kappa"]) == (
        0.6, 0.354839, 0.285714)
    assert three["lean"] is None


def test_the_statistics_are_for_the_reported_sheet_only(out):
    key, judge = build(out, limit=5)
    grade(out, key, judge)
    later = {**BASE, "at": "2026-12-10T10:00:00+00:00"}
    newer, _ = build(out, limit=4, base=later, new_sheet=True)
    assert newer[0]["sheet"] != key[0]["sheet"]
    grade(out, newer, judge)
    tables = sm.run(judge, base=BASE)
    assert [r["sheet"] for r in tables["status"] if r["reported"]] == [newer[0]["sheet"]]
    for name in ("agreement", "confusion", "contrast"):
        assert {r["sheet"] for r in tables[name]} == {newer[0]["sheet"]}, name
    # The status table still lists both sheets as complete.
    assert sorted(r["state"] for r in tables["status"]) == ["complete", "complete"]


def test_the_pending_row_has_every_status_column(out):
    pending = sm.run(out / "judge", base=BASE)["status"]
    assert len(pending) == 1
    key, judge = build(out)
    grade(out, key, judge)
    complete = sm.run(judge, base=BASE)["status"]
    assert list(pending[0]) == list(complete[0]) == list(sm.STATUS_COLUMNS)
    row = pending[0]
    assert (row["state"], row["sheet"], row["reported"], row["answers"]) == (
        "pending", None, False, 0)
    assert (row["paired_answers"], row["references_max_sentences"]) == (0, 0)
    assert row["declared_blind"] is None

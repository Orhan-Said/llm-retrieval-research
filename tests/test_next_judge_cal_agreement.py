"""The statistics of the judge calibration: Cohen's kappa, intervals that resample
questions, and the lean of a rater against the person. Literals marked by hand were
worked out on paper; the bootstrap ones come from the design, computed with lrr.stats."""

import numpy as np
import pytest

from lrr import stats
from lrr.next.judge_cal import agreement as ag

PERSON = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
RATER = [1, 1, 1, 1, 1, 0, 1, 0, 0, 0]
PAIRS = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_binary_kappa_by_hand():
    table = ag.confusion(PERSON, RATER, 2)
    assert table.tolist() == [[3.0, 1.0], [1.0, 5.0]]
    assert ag.kappa(table) == pytest.approx(7 / 12)


def test_three_level_kappa_unweighted_and_linear():
    person = [2, 2, 2, 1, 1, 0, 0, 0, 2, 0]
    rater = [2, 2, 1, 1, 0, 0, 0, 1, 2, 0]
    table = ag.confusion(person, rater, 3)
    assert ag.kappa(table) == pytest.approx(6 / 11)
    assert ag.kappa(table, weighted=True) == pytest.approx(32 / 47)


def test_kappa_is_undefined_when_both_raters_use_one_label():
    assert ag.kappa(ag.confusion([1, 1, 1], [1, 1, 1], 2)) is None
    assert ag.kappa(np.zeros((2, 2))) is None


def test_cluster_kappa_resamples_questions():
    low, high, undefined = ag.cluster_kappa(PAIRS, PERSON, RATER, 2)
    assert (round(low, 6), round(high, 6), undefined) == (0.0, 1.0, 135)
    both = [1, 0, 1, 0, 1, 0]
    assert ag.cluster_kappa([0, 0, 1, 1, 2, 2], both, both, 2) == (1.0, 1.0, 0)
    # every answer on one label for both: no draw has a kappa
    one = [1, 1, 1, 1, 1, 1]
    assert ag.cluster_kappa([0, 0, 1, 1, 2, 2], one, one, 2) == (None, None, 10000)
    # one question on each label for the person only: some draws hold one question
    mixed = [1, 1, 0, 0, 1, 1]
    low, high, undefined = ag.cluster_kappa([0, 0, 1, 1, 2, 2], mixed, one, 2)
    assert (low, high) == (0.0, 0.0) and 0 < undefined < 10000


def test_question_values_and_the_wilson_interval_over_questions():
    agree = [1, 1, 1, 1, 1, 0, 0, 1, 1, 1]
    values = ag.question_values(PAIRS, agree)
    assert values == [1.0, 1.0, 0.5, 0.5, 1.0]
    cell = stats.interval(values)
    assert (cell.mean, round(cell.low, 6), round(cell.high, 6)) == (0.8, 0.375535, 0.963776)


def test_lean_counts_and_paired_interval():
    out = ag.lean(PAIRS, [p == 1 for p in PERSON], [r == 1 for r in RATER])
    assert (out["lenient"], out["strict"]) == (1, 1)
    assert [round(out[k], 6) for k in ("lean", "lean_low", "lean_high", "lean_p")] == [
        0.0, -0.3, 0.3, 1.0]
    assert (out["person_yes"], out["rater_yes"]) == (0.6, 0.6)
    seven = ag.lean(list(range(7)), [False] * 6 + [True], [True] * 6 + [False])
    assert (seven["lenient"], seven["strict"]) == (6, 1)
    assert [round(seven[k], 6) for k in ("lean", "lean_low", "lean_high", "lean_p")] == [
        0.714286, 0.142857, 1.0, 0.019998]


def test_arm_weights_give_every_arm_the_same_total():
    assert ag.arm_weights(["P", "P", "P", "P", "W", "W"]) == [0.125] * 4 + [0.25, 0.25]


def test_weighted_agreement_kappa_and_ratio_interval():
    clusters = [0, 1, 2, 3, 0, 2]
    weights = ag.arm_weights(["P", "P", "P", "P", "W", "W"])
    person, rater = [1, 1, 0, 0, 1, 0], [1, 0, 0, 0, 1, 1]
    agree = [float(p == r) for p, r in zip(person, rater, strict=True)]
    table = ag.confusion(person, rater, 2, weights)
    assert float(np.trace(table) / table.sum()) == pytest.approx(0.625)
    assert ag.kappa(table) == pytest.approx(0.25)
    assert ag.question_values(clusters, agree, weights) == pytest.approx([1.5, 0.0, 0.5, 0.5])
    numerators = [w * x for w, x in zip(weights, agree, strict=True)]
    ratio, low, high, dropped = ag.cluster_ratio(clusters, numerators, weights)
    assert (round(ratio, 6), round(low, 6), round(high, 6), dropped) == (0.625, 0.25, 1.0, 0)


def test_cluster_ratio_unweighted():
    ratio, low, high, dropped = ag.cluster_ratio([0, 0, 1, 2, 2, 3], [1, 0, 1, 1, 1, 0],
                                                 [1, 1, 1, 1, 1, 1])
    assert (round(ratio, 6), round(low, 6), round(high, 6), dropped) == (
        0.666667, 0.25, 1.0, 0)


def test_mean_difference_through_paired_diff():
    judge = [1, 1, 0.75, 0.5, 0.25, 0, 0.75, 0, 1, 0]
    person = [1, 1, 1, 0.5, 0.5, 0, 0, 0, 1, 0]
    out = stats.paired_diff(ag.question_values(PAIRS, judge), ag.question_values(PAIRS, person))
    assert [round(out[k], 6) for k in ("diff", "low", "high", "p")] == [
        0.025, -0.1, 0.2, 0.90091]


def test_sides_with_judge_counts_only_disagreements():
    out = ag.sides_with_judge([0, 1, 2, 3], [True, False, True, False],
                              [True, True, False, False], [False, False, True, True])
    assert (out["n"], out["questions"], out["value"]) == (4, 4, 0.5)
    none = ag.sides_with_judge([0, 1], [True, False], [True, False], [True, False])
    assert (none["n"], none["value"]) == (0, None)


def test_paired_kappa_difference_uses_the_same_picks_for_both():
    same = ag.paired_kappa_diff(PAIRS, PERSON, RATER, RATER, 2)
    assert (same["value"], same["low"], same["high"], same["p"]) == (0.0, 0.0, 0.0, 1.0)
    better = ag.paired_kappa_diff(PAIRS, PERSON, PERSON, RATER, 2)
    assert better["value"] == pytest.approx(1 - 7 / 12)
    assert better["low"] >= 0.0
    # Draws where either kappa is undefined are dropped: at least those of the rater.
    assert better["undefined_draws"] >= 135


def test_sides_with_judge_weighted_by_arm():
    # Arms A, B, B, A, B: A's two answers weigh 1/4 each, B's three 1/6 each. The judge
    # and exact match disagree on the first four answers; the person sides with the
    # judge on the first only, so 0.25 / (0.25 + 1/6 + 1/6 + 0.25) = 0.3. Unweighted
    # it would be 1 / 4.
    weights = ag.arm_weights(["A", "B", "B", "A", "B"])
    out = ag.sides_with_judge(["q1", "q1", "q2", "q3", "q3"],
                              [True, False, True, False, True],
                              [True, True, False, True, True],
                              [False, False, True, False, True], weights)
    assert (out["n"], out["questions"], round(out["value"], 6)) == (4, 3, 0.3)

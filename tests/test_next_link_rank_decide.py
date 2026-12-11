"""The decision rules fixed before the run (lrr.next.link_rank.decide)."""

import numpy as np

from lrr.next.link_rank import decide


def test_the_exact_sign_test_is_two_sided():
    assert decide.sign_p(4, 0) == 0.125
    assert decide.sign_p(6, 0) == 0.03125
    assert round(decide.sign_p(7, 1), 4) == 0.0703
    assert decide.sign_p(0, 0) == 1.0


def test_alias_is_raised_only_with_a_positive_interval_and_a_passing_sign_test():
    assert decide.alias_raised({"low": 0.04, "ahead": 4, "behind": 0}) is False
    assert decide.alias_raised({"low": 0.1, "ahead": 6, "behind": 0}) is True
    assert decide.alias_raised({"low": 0.0, "ahead": 6, "behind": 0}) is False


def test_the_guard_classes_in_order_of_precedence():
    assert decide.guard_class({"low": -0.059, "high": 0.02}) == "not worse"
    assert decide.guard_class({"low": -0.06, "high": 0.02}) == "not worse"
    assert decide.guard_class({"low": -0.061, "high": 0.02}) == "inconclusive"
    assert decide.guard_class({"low": -0.05, "high": -0.001}) == "worse"


def test_no_churn_never_misses_the_margin():
    assert decide.null_inconclusive([], 147, -0.06, 50, 1) == 0.0


def test_a_margin_no_interval_can_reach_is_always_missed():
    # Differences of at most 0.5 cannot give an interval low of 1.0.
    assert decide.null_inconclusive([0.5] * 10, 147, 1.0, 5, 1) == 1.0


def test_the_simulation_draws_its_signs_from_the_seed():
    # One question that differs by 1: a plus sign gives the interval [1, 1] (not worse),
    # a minus sign [-1, -1] (worse). So the share missed is the share of minus signs
    # the seeded generator draws.
    rng = np.random.default_rng(7)
    minus = sum(rng.choice([-1.0, 1.0], size=1)[0] < 0 for _ in range(40))
    assert 0 < minus < 40
    assert decide.null_inconclusive([1.0], 1, -0.06, 40, 7) == minus / 40

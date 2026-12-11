"""The decision rules of the pg_bm25 follow-up, fixed before the run."""

import pytest

from lrr.next.pg_bm25 import decide, tables_quality


def test_reading_names_the_side_of_zero_an_interval_lies_on():
    assert decide.reading(0.019, 0.068) == "ahead"
    assert decide.reading(-0.095, -0.016) == "behind"
    assert decide.reading(-0.009, 0.028) == "level"


def test_equivalence_and_non_inferiority_against_the_margin():
    assert decide.equivalent(-0.0135, 0.0229, 0.03)
    assert not decide.equivalent(-0.0302, 0.0268, 0.03)
    assert decide.noninferior(-0.0130, 0.03)
    assert not decide.noninferior(-0.1076, 0.03)


def test_decision_level_is_bonferroni_over_the_claims():
    assert decide.decision_level(2) == 0.975
    assert decide.decision_level(1) == 0.95


def test_share_of_the_gap():
    assert decide.share(0.0833, 0.1276) == pytest.approx(0.6528, abs=1e-4)


def test_interaction_is_an_unpaired_bootstrap_of_two_group_means():
    assert decide.interaction([1, 0, 1, 1, 0.5], [0, 0, 0.5, 0]) == pytest.approx(
        (0.575, 0.15, 0.9))
    assert decide.interaction([0, 0, 0], [0, 0, 0, 0]) == (0.0, 0.0, 0.0)


def rows(store, variant, values):
    return [{"size": "S", "part": "lexical", "store": store, "variant": variant,
             "id": f"Q{i:03}", "type": "factoid", "subtype": "office", "hyphen_number": False,
             "answerable": True, "recall@5": v, "mrr": v} for i, v in enumerate(values)]


def top_row(pairs, a):
    return next(p for p in pairs if p["a"] == a and p["metric"] == "recall@5"
                and p["group"] == "all")


def test_h1_decides_on_the_bonferroni_interval_not_the_95_percent_one():
    # 120 questions, one ahead: the 95% interval [0, 0.025] lies inside the margin of
    # 0.03, the 97.5% interval [0, 0.0333] does not, so H1 is not decided.
    ahead = [1.0] + [0.0] * 119
    pairs = tables_quality.pair_rows(rows("pg_textsearch", "question", ahead)
                                     + rows("sqlite-fts5", "bm25", [0.0] * 120))
    h1 = top_row(pairs, "pg_textsearch/question")
    assert (h1["low"], h1["high"]) == (0.0, 0.025)
    assert h1["decision_level"] == 0.975
    assert (h1["decision_low"], h1["decision_high"]) == pytest.approx((0.0, 1 / 30))
    assert h1["decision"] is False


def test_h3_decides_non_inferiority_on_the_bonferroni_interval():
    # One question behind out of 120: the 95% low end -0.025 is above -0.03, the 97.5%
    # low end -0.0333 is not, so the hybrid is not shown non-inferior.
    behind = [0.0] + [1.0] * 119
    pairs = tables_quality.pair_rows(rows("paradedb-hybrid", "question", behind)
                                     + rows("study-hybrid", "terms", [1.0] * 120))
    h3 = top_row(pairs, "paradedb-hybrid/question")
    assert h3["low"] == -0.025
    assert h3["decision_low"] == pytest.approx(-1 / 30)
    assert h3["decision"] is False
    # H4's attribution is read only when the hybrid is ahead
    assert h3["attribution"] == ""

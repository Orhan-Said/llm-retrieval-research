"""What thirty questions can show, fixed before any question exists: the smallest
number of one-sided wins a paired interval needs, the detectable size at 80% power,
and the stratified spread of the published differences."""

import pytest

from lrr.next.common import PUBLISHED_RETRIEVAL
from lrr.next.real_vault import power


def test_the_floor_is_four_one_sided_wins_at_thirty_and_at_sixty():
    assert power.floor_count(30) == 4
    assert round(power.floor_diff(30), 6) == 0.133333
    assert power.floor_count(60) == 4
    assert round(power.floor_diff(60), 6) == 0.066667


def test_detectable_size_and_its_floor():
    assert round(power.mde(0.397, 30), 3) == 0.203
    assert round(power.mde80(0.133333, 0.124), 6) == 0.133333
    assert round(power.mde80(0.133333, 0.186), 6) == 0.186


def test_gap_and_sd_are_stratified_by_the_planned_mix():
    diffs = {"a": [1.0, 0.0], "b": [0.0, 0.0, 0.0]}
    assert power.stratified_gap(diffs, {"a": 1, "b": 1}) == 0.25
    assert power.stratified_sd(diffs, {"a": 1, "b": 1}) == pytest.approx(0.5)


def test_simulated_power_hits_only_on_the_side_of_the_gap():
    assert power.simulated_power({"a": [1.0] * 5}, {"a": 30}, 20, 200, 7) == 1.0
    assert power.simulated_power({"a": [0.0] * 5}, {"a": 30}, 20, 200, 7) == 0.0
    assert power.simulated_power({"a": [-1.0, 0.0]}, {"a": 30}, 20, 200, 7) == 1.0


def test_plan_counts_follow_the_mapping():
    assert power.plan_counts("multi-hop", 30) == {"factoid": 10, "multi-hop": 12,
                                                  "backlink": 4, "cross-note": 4}
    assert power.plan_counts("opaque", 60) == {"factoid": 20, "opaque": 24,
                                               "backlink": 8, "cross-note": 8}


TOY = {"factoid": [1.0, 0.0], "multi-hop": [0.0, 0.0], "opaque": [1.0, 1.0],
       "backlink": [1.0, 1.0], "cross-note": [0.0, 1.0]}
REALIZED = {"note/fact": 8, "link/hop": 10, "backlink/pages_linking": 4,
            "folder/two_notes": 4}


def test_power_rows_add_the_counts_the_v2_file_has(monkeypatch):
    # A shortfall leaves 26 questions: the floor is then 4 of 26, not 4 of 30, and the
    # spread is reweighted to 8, 10, 4 and 4. By hand: gap (8 * 0.5 + 4 + 4 * 0.5) / 26,
    # sd sqrt((8 * 0.5 + 4 * 0.5) / 26), mde 2.80159 * sd / sqrt(26).
    monkeypatch.setattr(power, "published_diffs", lambda *_: TOY)
    rows = power.power_rows(("vault-S",), sims=2, draws=50, realized=REALIZED)
    assert [(r["counts"], r["mapping"], r["n"]) for r in rows if r["method"] == "bm25"] == [
        ("plan", "multi-hop", 30), ("plan", "multi-hop", 60), ("v2", "multi-hop", 26),
        ("plan", "opaque", 30), ("plan", "opaque", 60), ("v2", "opaque", 26)]
    (mine,) = [r for r in rows if (r["method"], r["counts"], r["mapping"]) ==
               ("bm25", "v2", "multi-hop")]
    assert mine["mix"] == "factoid=8 multi-hop=10 backlink=4 cross-note=4"
    assert (round(mine["gap"], 6), round(mine["sd"], 6), round(mine["mde"], 6)) == (
        0.384615, 0.480384, 0.263941)
    assert (mine["floor_count"], round(mine["floor_diff"], 6), round(mine["mde80"], 6)) == (
        4, 0.153846, 0.263941)
    assert power.power_rows(("vault-S",), sims=2, draws=50)[2]["counts"] == "plan"


DESIGN_TABLE = [  # the design's table, n = 30: pair, source, mapping, gap, sd, mde
    (("bm25", "dense"), "vault-S", "multi-hop", 0.184, 0.364, 0.186),
    (("bm25", "dense"), "vault-S", "opaque", 0.089, 0.391, 0.200),
    (("bm25", "dense"), "vault-L", "multi-hop", 0.219, 0.394, 0.202),
    (("bm25", "dense"), "vault-XL", "multi-hop", 0.233, 0.412, 0.211),
    (("graph_expand", "hybrid_rerank"), "vault-S", "multi-hop", -0.019, 0.243, 0.124),
    (("graph_expand", "hybrid_rerank"), "vault-S", "opaque", 0.003, 0.302, 0.154),
    (("graph_expand", "hybrid_rerank"), "vault-L", "multi-hop", -0.014, 0.274, 0.140),
    (("graph_expand", "hybrid_rerank"), "vault-XL", "multi-hop", 0.012, 0.165, 0.084),
    (("graph_expand", "hybrid_rerank"), "vault-XL", "opaque", 0.303, 0.195, 0.100)]


@pytest.mark.skipif(not (PUBLISHED_RETRIEVAL / "vault-S__bm25__bge-base.jsonl").exists(),
                    reason="the published retrieval rows are not present")
@pytest.mark.parametrize(("pair", "source", "mapping", "gap", "sd", "size"), DESIGN_TABLE)
def test_the_published_rows_give_the_design_power_table(pair, source, mapping, gap, sd, size):
    diffs = power.published_diffs(source, *pair)
    plan = power.plan_counts(mapping, 30)
    found = power.stratified_sd(diffs, plan)
    # The design rounds to 3 places; vault-XL's gap is 0.2325 exactly, which the design
    # rounds up and a float gives as 0.23249999, so allow half a unit in the last place.
    assert (power.stratified_gap(diffs, plan), found, power.mde(found, 30)) == pytest.approx(
        (gap, sd, size), abs=5e-4 + 1e-9)

"""Carriers, mention counts and the nested placement of the same_subject follow-up
(lrr.next.same_subject.plan)."""

import random
from fractions import Fraction

import pytest

from lrr.corpus import ROOT
from lrr.next.same_subject import plan
from lrr.vault.build import make

S_ROOT = ROOT / "data" / "vault" / "S"


@pytest.fixture(scope="module")
def s_df():
    return plan.project_df(S_ROOT)


def test_counts_keep_the_small_vault_share():
    df = {"A": 8, "B": 13}
    assert plan.mention_counts(df, Fraction(79), Fraction(1), 31205) == {"A": 632, "B": 1027}
    assert plan.mention_counts(df, Fraction(7), Fraction(1), 2765) == {"A": 56, "B": 91}
    assert plan.mention_counts(df, Fraction(79), Fraction(1, 4), 31205) == {"A": 158, "B": 257}
    assert plan.mention_counts(df, Fraction(79), Fraction(1, 2), 31205) == {"A": 316, "B": 514}


def test_every_position_plan_is_proportional_to_df():
    assert plan.mention_counts({"A": 1, "B": 3}, Fraction(79), None, 100) == {"A": 25, "B": 75}


def test_more_mentions_than_positions_is_refused():
    with pytest.raises(ValueError, match="only 100"):
        plan.mention_counts({"A": 8}, Fraction(79), Fraction(1), 100)


def test_factor_of_the_published_sizes():
    assert plan.factor(34400) == Fraction(79)
    assert plan.factor(3440) == Fraction(7)


def test_project_df_of_vault_s(s_df):
    assert len(s_df) == 30
    assert sum(s_df.values()) == 253
    assert s_df["Project Vluho"] == 8
    assert s_df["Project Quoudirn"] == 13
    assert s_df["Project Giapu"] == 12
    # The three codewords that Porter stems (paegatru, skeisti, skocofi).
    assert s_df["Project Paegatrus"] == 8
    assert s_df["Project Skeistis"] == 6
    assert s_df["Project Skocofis"] == 10


def test_planned_totals_with_the_real_df(s_df):
    xl = Fraction(79)
    totals = {d: plan.mention_counts(s_df, xl, d, 22120)
              for d in (Fraction(1), Fraction(1, 2), Fraction(1, 4), None)}
    assert [sum(c.values()) for c in totals.values()] == [19987, 9994, 4997, 22120]
    assert [c["Project Vluho"] for c in totals.values()] == [632, 316, 158, 699]
    assert [c["Project Quoudirn"] for c in totals.values()] == [1027, 513, 257, 1137]
    at_l = plan.mention_counts(s_df, Fraction(7), Fraction(1), 1960)
    assert sum(at_l.values()) == 1771
    assert (at_l["Project Vluho"], at_l["Project Quoudirn"]) == (56, 91)


def test_carrier_counts_by_size():
    xl = make("XL")[1]
    eligible = plan.carriers(xl, "eligible")
    assert len(eligible) == 22120
    assert len(plan.carriers(xl, "any")) == 31205
    assert not {n.type for n in eligible} & {"incident", "decision", "project"}
    small = make("L")[1]
    assert len(plan.carriers(small, "eligible")) == 1960
    assert len(plan.carriers(small, "any")) == 2765


def test_densities_are_nested(s_df):
    positions = [f"N{i:05d}" for i in range(22120)]
    assigned = plan.assign(positions, s_df, random.Random(1), random.Random(2))
    picked = {}
    for density in (Fraction(1, 4), Fraction(1, 2), Fraction(1), None):
        counts = plan.mention_counts(s_df, Fraction(79), density, len(positions))
        picked[density] = plan.select(assigned, counts)
    quarter, half, one, every = picked.values()
    assert set(quarter) <= set(half) <= set(one) <= set(every)
    assert len(every) == 22120
    assert len(one) == 19987
    assert all(half[t] == every[t] for t in half)


def test_select_names_a_project_that_lacks_positions():
    assigned = [("N1", "Project A", 0), ("N2", "Project B", 1)]
    with pytest.raises(ValueError, match="Project A: 2 mentions"):
        plan.select(assigned, {"Project A": 2, "Project B": 1})


def test_largest_remainder_breaks_ties_by_name():
    exact = {"B": Fraction(1, 2), "A": Fraction(1, 2), "C": Fraction(1)}
    # total floor(2 + 1/2) = 2: C gets 1, the one unit left goes to A before B.
    assert plan.largest_remainder(exact) == {"B": 0, "A": 1, "C": 1}

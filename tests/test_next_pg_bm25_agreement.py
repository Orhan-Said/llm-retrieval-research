"""How far two rankings agree: shared chunks at a depth, rank-biased overlap, and
whether the first chunks are identical."""

import pytest

from lrr.next.pg_bm25 import agreement


def test_overlap_counts_shared_items_among_the_first_n():
    assert agreement.overlap_at([1, 2, 3], [3, 4, 1], 3) == 2 / 3
    assert agreement.overlap_at([1, 2], [2, 1], 10) == 2 / 10
    assert agreement.overlap_at([], [], 10) == 0.0


def test_rbo_is_the_extrapolated_rank_biased_overlap():
    assert agreement.rbo([1, 2, 3], [1, 3, 2], 0.9) == pytest.approx(0.955)
    assert agreement.rbo([1, 2, 3], [2, 1, 3], 0.9) == pytest.approx(0.9)
    assert agreement.rbo([1, 2, 3], [1, 2, 3], 0.9) == pytest.approx(1.0)
    assert agreement.rbo([1, 2, 3], [4, 5, 6], 0.9) == 0.0
    assert agreement.rbo([], [], 0.9) == 1.0
    assert agreement.rbo([], [1], 0.9) == 0.0
    # lists are cut to the shorter length before the overlap is read
    assert agreement.rbo([1, 2, 3, 9], [1, 3, 2], 0.9) == pytest.approx(0.955)


def test_identical_prefix_compares_the_first_n_in_order():
    assert agreement.identical_prefix([1, 2, 3, 4], [1, 2, 3, 5], 3)
    assert not agreement.identical_prefix([1, 2, 3], [1, 3, 2], 3)
    assert not agreement.identical_prefix([1, 2], [1, 2, 3], 3)


def test_agreement_row_averages_over_the_shared_questions():
    rows = [{"id": "A", "chunks": [1, 2, 3], "notes": ["x", "y"]},
            {"id": "B", "chunks": [4, 5], "notes": ["z"]}]
    reference = [{"id": "A", "chunks": [1, 2, 3], "notes": ["x", "y"]},
                 {"id": "B", "chunks": [6, 7], "notes": ["w"]},
                 {"id": "C", "chunks": [1], "notes": ["v"]}]
    row = agreement.agreement_row(rows, reference)
    assert row["questions"] == 2
    assert row["top10_overlap"] == pytest.approx((0.3 + 0.0) / 2)
    assert row["top5_note_overlap"] == pytest.approx((0.4 + 0.0) / 2)
    assert row["rbo30"] == pytest.approx(0.5)
    assert row["identical_top10"] == pytest.approx(0.5)

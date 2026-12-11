"""The family-clustered bootstrap of the global_q contrasts and arm means."""

import pytest

from lrr import stats
from lrr.next.global_q import stats as cluster

A = [0.2, 0.9, 0.4, 1.0, 0.0, 0.7]
B = [0.1, 0.5, 0.6, 0.3, 0.0, 0.2]


def test_singleton_clusters_give_the_paired_bootstrap():
    out = cluster.cluster_paired_diff(A, B, ["a", "b", "c", "d", "e", "f"])
    assert out == stats.paired_diff(A, B)
    assert out["diff"] == pytest.approx(0.25)
    assert out["high"] == pytest.approx(0.5)
    assert round(out["p"], 6) == 0.036996
    assert out["low"] < 1e-9


def test_a_cluster_is_resampled_as_one_unit():
    out = cluster.cluster_paired_diff([1, 1, 0, 0], [0, 0, 0, 0], ["x", "x", "y", "y"])
    assert out["diff"] == 0.5
    assert out["low"] == 0.0
    assert out["high"] == 1.0


def test_clusters_of_unequal_size_weight_questions_not_clusters():
    # Drawing x twice gives (1 + 1 + 1 + 1) / 4 = 1; x and y give 2 / 3.
    out = cluster.cluster_paired_diff([1, 1, 0], [0, 0, 0], ["x", "x", "y"])
    assert out["diff"] == pytest.approx(2 / 3)
    assert out["high"] == 1.0
    assert out["low"] == 0.0


def test_the_cluster_interval_of_a_mean():
    cell = cluster.cluster_interval([1, 1, 0, 0], ["x", "x", "y", "y"])
    assert cell.mean == 0.5
    assert (cell.low, cell.high) == (0.0, 1.0)
    assert cell.method == "cluster"
    empty = cluster.cluster_interval([], [])
    assert empty.method == "none"


def test_mismatched_inputs_are_refused():
    with pytest.raises(ValueError, match="same questions"):
        cluster.cluster_paired_diff([1.0], [1.0, 0.0], ["x"])
    with pytest.raises(ValueError, match="one cluster per"):
        cluster.cluster_paired_diff([1.0, 0.0], [1.0, 0.0], ["x"])

"""Per-query geometry of the embed_gap follow-up, against values worked out by hand
for three unit vectors in the plane."""

import numpy as np
import pytest

from lrr.bench.data import BenchData, exact_kth
from lrr.next.embed_gap import geometry
from lrr.next.embed_gap.kinds import Kind

ROWS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
QUERY = np.array([0.6, 0.8])


def test_distances_and_relative_contrast():
    np.testing.assert_allclose(geometry.distances(ROWS @ QUERY), [0.894427, 0.632456, 1.788854],
                               atol=1e-6)
    assert geometry.relative_contrast(ROWS, QUERY, k=1) == pytest.approx(1.747547, abs=1e-6)
    assert geometry.relative_contrast(ROWS, QUERY, k=1, own=1) == pytest.approx(1.5, abs=1e-9)


def test_lid_and_dropped_duplicates():
    assert geometry.lid_mle(np.array([1.0, 2.0, 4.0])) == pytest.approx(1.442695, abs=1e-6)
    kept, dropped = geometry.drop_zero(np.array([0.0, 1.0, 2.0, 4.0]))
    np.testing.assert_array_equal(kept, [1.0, 2.0, 4.0])
    assert dropped == 1
    assert geometry.lid_mle(kept) == pytest.approx(1.442695, abs=1e-6)


def test_centroid_stats():
    got = geometry.centroid_stats(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))
    assert got["centroid_cos"] == pytest.approx(0.0, abs=1e-12)
    assert got["centroid_gap"] == pytest.approx(1.414214, abs=1e-6)


def test_spearman():
    assert geometry.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert geometry.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_geometry_rows_per_query_and_per_kind():
    indexed = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    queries = np.array([[0.6, 0.8]], dtype=np.float32)
    data = BenchData("toy", ["a"] * 4, ["A"] * 4, indexed, ["q"], queries,
                     exact_kth(indexed, queries, k=2))
    asked = [Kind("held-out", data, None, None, None, [7]),
             Kind("in-index", data, [3], None, None, [3])]
    rows = geometry.geometry_rows(indexed, asked, "P0", "toy", positions={7: 2, 3: 0}, k=2,
                                  sweep=(2,))
    held, kind_row, own = rows[0], rows[1], rows[2]
    # The held-out query is an exact copy of row 3: one zero distance, then row 1.
    assert (held["queries"], held["query_id"], held["position"]) == ("held-out", 7, 2)
    assert held["top1_sim"] == pytest.approx(1.0, abs=1e-6)
    assert held["kth_sim"] == pytest.approx(0.8, abs=1e-6)
    assert held["rc10"] == pytest.approx(1.310657, abs=1e-5)
    assert held["lid2"] == pytest.approx(5.770780, abs=1e-5)
    assert (held["zero_distances"], held["twin"]) == (1, True)
    assert kind_row["kind_row"] is True
    assert kind_row["centroid_cos"] == pytest.approx(0.948683, abs=1e-5)
    assert kind_row["centroid_gap"] == pytest.approx(0.570088, abs=1e-5)
    assert kind_row["n"] == 1
    # In the index, its own row is left out of every measure.
    assert own["top1_sim"] == pytest.approx(0.8, abs=1e-6)
    assert own["kth_sim"] == pytest.approx(0.6, abs=1e-6)
    assert own["rc10"] == pytest.approx(1.235710, abs=1e-5)
    assert (own["zero_distances"], own["twin"]) == (0, False)

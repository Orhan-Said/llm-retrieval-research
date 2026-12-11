"""The in-process stores of store_ops driven for real on 300 random vectors: filtered
search must equal a brute-force filtered scan, writes must be readable at once, and
LanceDB's read consistency and optimize() must behave as its documentation says."""

import numpy as np
import pytest
from next_store_ops_toy import toy_meta, unit

from lrr.next.store_ops.lance_store import MetaLance
from lrr.next.store_ops.local_stores import MaskedNumpy, MetaSqliteVec
from lrr.next.store_ops.meta import filtered_recall, filtered_truth, mask
from lrr.next.store_ops.settings import Cond, Filter

VECTORS, QUERIES = unit(300, 16, 7), unit(12, 16, 8)
META = toy_meta(30)
IDS = np.arange(300)
LOW = Filter("low", "test", 0.4, (Cond("division", "lt", 2),))
CONJ = Filter("conj", "test", 0.2, (Cond("type", "eq", "incident"),
                                     Cond("severity", "eq", "SEV1"), Cond("year", "eq", 2023)))

EXACT = {
    "numpy": lambda root: MaskedNumpy(root, "ops_t_numpy"),
    "sqlite-meta": lambda root: MetaSqliteVec(root, "ops_t_meta", partition=False),
    "sqlite-partition": lambda root: MetaSqliteVec(root, "ops_t_part", partition=True),
    "lance-flat": lambda root: MetaLance(root, "ops_t_flat", indexed=False, scalar=False),
    "lance-scalar": lambda root: MetaLance(root, "ops_t_scalar", indexed=False, scalar=True),
}


def built(make, root, rows=IDS):
    store = make(root)
    store.drop()  # dropping a store that was never built must not fail
    order = np.random.default_rng(1).permutation(rows)
    store.build(order, VECTORS[order], META.take(order))
    return store


@pytest.mark.parametrize("make", list(EXACT.values()), ids=list(EXACT))
def test_exact_stores_return_the_filtered_brute_force_top_ten(make, tmp_path):
    store = built(make, tmp_path)
    assert store.count() == 300
    for f, matching in ((LOW, 120), (CONJ, 60)):
        m = mask(f, META)
        assert int(m.sum()) == matching
        truth = filtered_truth(VECTORS, QUERIES, m)
        variant = store.variants[0]
        store.use_variant(variant, f, QUERIES[0], 10)
        for i, query in enumerate(QUERIES):
            rows = store.search(query, 10, variant, f)
            assert len(rows) == 10
            assert filtered_recall(VECTORS, query, rows, float(truth.kth[i]), m) == (1.0, 0)
    store.drop()


@pytest.mark.parametrize("make", list(EXACT.values()), ids=list(EXACT))
def test_writes_are_visible_and_deletes_are_gone(make, tmp_path):
    store = built(make, tmp_path, np.arange(270))
    new = np.arange(270, 300)
    store.insert(new, VECTORS[new], META.take(new))
    store.update(np.arange(10), VECTORS[10:20])
    store.delete(np.arange(20, 50))
    assert store.count() == 270
    assert np.array_equal(store.lookup([285])[285], VECTORS[285])
    assert np.array_equal(store.lookup([0])[0], VECTORS[10])
    assert store.lookup([25]) == {}
    assert store.exact_search(VECTORS[285], 10)[0] == 285
    variant = store.variants[0]
    for query in QUERIES:
        assert not set(store.search(query, 10, variant, None)) & set(range(20, 50))
        assert not set(store.search(query, 10, variant, LOW)) & set(range(20, 50))
    store.drop()


def test_lance_prefilter_is_passed_explicitly(tmp_path):
    store = built(lambda root: MetaLance(root, "ops_t_hnsw", indexed=True, scalar=False),
                  tmp_path)
    assert store.query(QUERIES[0], 10, "ef15", LOW)._postfilter is False
    assert store.query(QUERIES[0], 10, "ef15", None)._postfilter is None


def test_lance_reader_without_consistency_misses_a_write_from_another_handle(tmp_path):
    writer = built(lambda root: MetaLance(root, "ops_t_rc", indexed=False, scalar=False),
                   tmp_path, np.arange(300))
    stale = MetaLance(tmp_path, "ops_t_rc", indexed=False, scalar=False, consistency_s=None)
    fresh = MetaLance(tmp_path, "ops_t_rc", indexed=False, scalar=False, consistency_s=0.0)
    stale.attach()
    fresh.attach()
    extra = np.array([300])
    writer.insert(extra, unit(1, 16, 9), toy_meta(1).take(np.array([0])))
    assert stale.lookup([300]) == {}
    assert list(fresh.lookup([300])) == [300]


def test_lance_optimize_indexes_new_rows(tmp_path):
    store = built(lambda root: MetaLance(root, "ops_t_opt", indexed=True, scalar=False),
                  tmp_path)
    new = np.arange(300, 330)
    store.insert(new, unit(30, 16, 10), toy_meta(3).take(np.arange(30)))
    assert store.info()["unindexed_rows"] == 30
    timings = store.maintain()
    assert list(timings) == ["maintain_s"]
    assert store.info()["unindexed_rows"] == 0
    assert store.count() == 330


def test_sqlite_records_its_durability(tmp_path):
    store = built(lambda root: MetaSqliteVec(root, "ops_t_wal", partition=False, wal=True),
                  tmp_path)
    assert store.durability()["journal_mode"] == "wal"
    plain = built(lambda root: MetaSqliteVec(root, "ops_t_rb", partition=False), tmp_path)
    assert plain.durability()["journal_mode"] == "delete"

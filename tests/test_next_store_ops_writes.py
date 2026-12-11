"""The write plan of benchmark 2, the live rows after each phase, scoring by the
current vector of each returned id, and the visibility checks."""

import numpy as np
import pytest
from next_store_ops_toy import toy_meta

from lrr.next.store_ops import meta as ops_meta
from lrr.next.store_ops.writes import (
    PHASES,
    contents_after,
    phase_scores,
    plan_writes,
    visibility,
)


@pytest.fixture(scope="module")
def plan():
    return plan_writes(toy_meta(30), seed=5, held_out=range(4, 5), updates=30, deletes=30,
                       visible=10)


def test_plan_is_disjoint_and_sized(plan):
    sizes = [len(plan.base), len(plan.insert), len(plan.update), len(plan.delete),
             len(plan.visible_insert), len(plan.visible_update), len(plan.visible_delete)]
    assert sizes == [240, 60, 30, 30, 10, 10, 10]
    assert not set(plan.base) & set(plan.insert)
    assert set(plan.base) | set(plan.insert) == set(range(300))
    assert sorted(plan.update_from) == sorted(plan.update)
    assert all(a != b for a, b in zip(plan.update, plan.update_from, strict=True))
    assert set(plan.visible_insert) <= set(plan.insert)
    assert set(plan.visible_update) <= set(plan.update)
    assert set(plan.visible_delete) <= set(plan.delete)
    assert all(toy_meta(30).division[i] == 4 for i in plan.insert)


def test_plan_is_the_same_for_the_same_seed(plan):
    again = plan_writes(toy_meta(30), seed=5, held_out=range(4, 5), updates=30, deletes=30,
                        visible=10)
    other = plan_writes(toy_meta(30), seed=6, held_out=range(4, 5), updates=30, deletes=30,
                        visible=10)
    assert again == plan
    assert len(again.update) == 30
    assert other.update != plan.update  # a different seed draws different rows
    assert set(other.insert) == set(plan.insert)  # the held-out division does not move


def test_evidence_recall_dedupes_notes_and_skips_unanswerable_questions():
    from types import SimpleNamespace

    from lrr.next.store_ops.run_filtered import evidence_scores

    inputs = SimpleNamespace(data=SimpleNamespace(docs=["a", "a", "b", "c"]),
                             evidence=[[["b"], ["z"]], [], [["c"]]])
    answers = [[0, 1, 2], [3], [0, 7]]  # row 7 is out of range and is skipped
    assert evidence_scores(inputs, answers) == [0.5, 0.0]  # type: ignore[arg-type]


def test_contents_after_each_phase(plan):
    vectors = np.arange(300, dtype=np.float32)[:, None] * np.ones((1, 2), dtype=np.float32)
    counts = [len(contents_after(phase, plan, vectors)[0]) for phase in PHASES]
    assert PHASES == ("base", "inserted", "inserted_maintained", "updated", "deleted",
                      "deleted_maintained")
    assert counts == [240, 300, 300, 300, 270, 270]
    ids, live = contents_after("updated", plan, vectors)
    row = {int(i): float(v[0]) for i, v in zip(ids, live, strict=True)}
    first, source = plan.update[0], plan.update_from[0]
    assert row[first] == float(source)
    ids, _ = contents_after("deleted", plan, vectors)
    assert not set(ids.tolist()) & set(plan.delete)


SWAP = np.eye(3, dtype=np.float32)


def test_phase_scores_detect_a_stale_update():
    # after the update, row 0 holds the old vector of row 1 and row 1 that of row 0
    live = SWAP[[1, 0, 2]]
    query = SWAP[[0]]
    stale = phase_scores([[0]], np.arange(3), live, query, k=1)
    fresh = phase_scores([[1]], np.arange(3), live, query, k=1)
    assert stale["recall_per_query"] == [0.0]
    assert fresh["recall_per_query"] == [1.0]
    assert (stale["violations"], stale["ghosts"], stale["short"]) == (0, 0, 0)


def test_phase_scores_count_deleted_rows_as_ghosts_and_filter_misses_as_violations():
    live_ids = np.array([0, 2])
    scores = phase_scores([[1, 0]], live_ids, SWAP[[0, 2]], SWAP[[0]], k=2,
                          m=np.array([True, True, False]))
    assert scores["ghosts"] == 1
    assert scores["violations"] == 1  # row 1 is gone, so it is a ghost and a violation
    assert scores["recall_per_query"] == [1.0]  # only row 0 is live and passes
    assert scores["short"] == 0


class GoneStore:
    def lookup(self, _ids):
        return {}

    def exact_search(self, _vector, _k):
        return [99]


def test_visibility_of_deleted_rows_counts_absence():
    ids = list(range(10))
    vectors = {i: np.ones(2, dtype=np.float32) for i in ids}
    assert visibility(GoneStore(), ids, vectors, deleted=True) == {"lookup_ok": 10,
                                                                   "exact_ok": 10}
    assert visibility(GoneStore(), ids, vectors, deleted=False) == {"lookup_ok": 0,
                                                                    "exact_ok": 0}


@pytest.mark.skipif(not (ops_meta.ROOT / "data" / "vault" / "XL").exists(),
                    reason="needs data/vault/XL")
def test_plan_on_the_xl_chunks():
    from lrr.corpus import chunk_documents, load_documents
    from lrr.vault.build import make
    _, notes, _ = make("XL")
    chunks = chunk_documents(load_documents("vault-XL"), 256, 32)
    meta = ops_meta.chunk_meta([c.doc for c in chunks], notes)
    full = plan_writes(meta)
    assert (len(full.base), len(full.insert), len(full.update), len(full.delete)) == (
        30960, 3440, 1000, 3440)

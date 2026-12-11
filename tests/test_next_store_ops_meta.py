"""Chunk metadata, filter masks, exact filtered truth and its scoring, lift, the load
order and the equivalence rule of the store_ops follow-up."""

from collections import Counter

import numpy as np
import pytest
from next_store_ops_toy import toy_meta

from lrr.next.store_ops import meta as ops_meta
from lrr.next.store_ops.meta import (
    chunk_meta,
    equivalent,
    filtered_recall,
    filtered_truth,
    lift,
    load_order,
    mask,
)
from lrr.next.store_ops.settings import FILTERS, Cond, Filter, held_out_divisions
from lrr.vault.notes import Note


def one(*conds: Cond) -> Filter:
    return Filter("t", "test", 0.1, conds)


def test_mask_of_each_condition():
    meta = toy_meta()
    assert np.flatnonzero(mask(one(Cond("division", "lt", 2)), meta)).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(mask(one(Cond("division", "ge", 3)), meta)).tolist() == [6, 7, 8, 9]
    assert np.flatnonzero(mask(one(Cond("type", "in", ("incident",))), meta)).tolist() == [
        0, 2, 4, 6, 8]
    both = one(Cond("type", "eq", "incident"), Cond("severity", "eq", "SEV1"),
               Cond("year", "eq", 2023))
    assert np.flatnonzero(mask(both, meta)).tolist() == [0, 4]


AXES = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0.6, 0.8, 0, 0]],
                dtype=np.float32)
QUERY = np.array([1, 0, 0, 0], dtype=np.float32)
OUT_ZERO = np.array([False, True, True, True, True])


def test_filtered_truth_on_axis_vectors():
    truth = filtered_truth(AXES, QUERY[None, :], OUT_ZERO, k=1)
    assert truth.top.tolist() == [[4]]
    assert truth.kth.tolist() == pytest.approx([0.6])


def test_recall_counts_rows_outside_the_filter_as_violations():
    kth = 0.6
    assert filtered_recall(AXES, QUERY, [0], kth, OUT_ZERO, k=1) == (0.0, 1)
    assert filtered_recall(AXES, QUERY, [4], kth, OUT_ZERO, k=1) == (1.0, 0)
    assert filtered_recall(AXES, QUERY, [4, 4], kth, OUT_ZERO, k=1) == (1.0, 0)


def test_a_filter_with_fewer_rows_than_k_is_scored_out_of_its_rows():
    only_two = np.array([False, False, False, True, True])
    truth = filtered_truth(AXES, QUERY[None, :], only_two, k=10)
    assert truth.top.tolist() == [[4, 3]]
    assert filtered_recall(AXES, QUERY, [4, 3], float(truth.kth[0]), only_two, k=10) == (
        1.0, 0)
    assert filtered_recall(AXES, QUERY, [4], float(truth.kth[0]), only_two, k=10) == (0.5, 0)


def test_lift_is_share_in_top_n_over_selectivity():
    vectors = np.array([[0.9, 0], [0.8, 0], [0.1, 0], [0.0, 0]], dtype=np.float32)
    query = np.array([[1, 0]], dtype=np.float32)
    assert lift(query, vectors, np.array([True, False, False, False]), top_n=2) == 2.0


def test_load_order_is_the_seeded_permutation():
    assert load_order(10, seed=3).tolist() == [9, 6, 0, 2, 1, 4, 7, 5, 3, 8]


def test_equivalence_needs_every_interval_inside_the_margin():
    assert equivalent([(-0.02, 0.01), (-0.01, 0.02)]) is True
    assert equivalent([(-0.02, 0.01), (-0.04, 0.0)]) is False
    assert equivalent([(-0.03, 0.03)]) is True


def note(title: str, type_: str, division: int, **front: object) -> Note:
    return Note(title, type_, division, {"type": type_, **front})


def test_chunk_meta_reads_type_severity_and_year_and_takes_division_from_the_generator():
    notes = [note("A", "incident", 3, severity="SEV1", date="2023-05-01"),
             note("B", "person", 0)]
    meta = chunk_meta(["A", "A", "B"], notes)
    assert meta.division.tolist() == [3, 3, 0]
    assert meta.type.tolist() == ["incident", "incident", "person"]
    assert meta.severity.tolist() == ["SEV1", "SEV1", ""]
    assert meta.year.tolist() == [2023, 2023, 0]
    assert meta.take(np.array([2, 0])).division.tolist() == [0, 3]


def test_chunk_meta_refuses_titles_the_generator_does_not_know():
    with pytest.raises(ValueError, match="Nope"):
        chunk_meta(["Nope"], [note("A", "person", 0)])


def test_held_out_divisions_are_the_last_tenth():
    assert held_out_divisions(400) == range(360, 400)
    assert held_out_divisions(5) == range(4, 5)


def test_xl_metadata_matches_the_design_counts():
    from lrr.vault.build import make
    _, notes, _ = make("XL")
    titles = [n.title for n in notes]
    meta = chunk_meta(titles, notes)
    counts = [int(mask(f, meta).sum()) for f in FILTERS]
    assert counts == [15800, 3160, 395, 17200, 3600, 276, 395]


@pytest.mark.skipif(not (ops_meta.ROOT / "data" / "vault" / "XL").exists(),
                    reason="needs data/vault/XL")
def test_xl_chunk_counts():
    from lrr.corpus import chunk_documents, load_documents
    from lrr.vault.build import make
    _, notes, _ = make("XL")
    chunks = chunk_documents(load_documents("vault-XL"), 256, 32)
    meta = chunk_meta([c.doc for c in chunks], notes)
    assert len(chunks) == 34400
    assert [int(mask(f, meta).sum()) for f in FILTERS] == [17200, 3440, 430, 17200, 3600,
                                                          276, 430]
    incidents = np.flatnonzero(meta.type == "incident")
    assert (int(incidents.min()), int(incidents.max())) == (10400, 13999)
    assert Counter(meta.type.tolist())["incident"] == 3600

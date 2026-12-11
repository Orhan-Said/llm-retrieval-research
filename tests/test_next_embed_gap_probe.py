"""The embed_gap probe: the published split, the kinds of query asked on each
passage variant, and one pass of builds and questions against an exact store."""

import numpy as np
import pytest
from next_embed_gap_toy import ExactStore

from lrr.bench.data import BenchData, exact_kth
from lrr.bench.probe_ann import make_split
from lrr.next.embed_gap import kinds, probe

P0_NAMES = ["questions/QI", "questions/Q0", "questions/QS", "held-out", "in-index",
            "held-out+offset", "held-out~0.5", "held-out~0.75", "held-out~1.0", "held-out~1.5",
            "foreign"]


def unit(rows, seed):
    raw = np.random.default_rng(seed).normal(size=(rows, 3)).astype(np.float32)
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def parts():
    vectors, queries = unit(30, 1), unit(4, 2)
    data = BenchData("toy", [f"t{i}" for i in range(30)], [f"D{i}" for i in range(30)],
                     vectors, [f"q{i}" for i in range(4)], queries, exact_kth(vectors, queries))
    return make_split(data, 4, 20261209)


@pytest.fixture(scope="module")
def questions():
    return {"QI": unit(4, 2), "Q0": unit(4, 3)}


def test_the_published_split_hashes_come_back():
    assert probe.split_hashes(34400, 180) == ("52f458c75ac24e1a", "01851a49f0c31ad9")


def test_kinds_on_each_passage_variant(parts, questions):
    found = kinds.probe_kinds(parts, "P0", questions, unit(4, 4), ["F1", "F2", "F3", "F4"])
    assert [k.name for k in found] == P0_NAMES
    assert [k.query_variant for k in found[:3]] == ["QI", "Q0", "QS"]
    assert [k.perturb for k in found[6:10]] == [0.5, 0.75, 1.0, 1.5]
    assert found[4].own == parts.own
    assert found[3].ids == parts.held_out_ids
    assert found[10].ids == ["F1", "F2", "F3", "F4"]
    assert all(len(k.data.queries) == 4 for k in found)
    headed = kinds.probe_kinds(parts, "PH", questions, None, [])
    assert [k.name for k in headed] == P0_NAMES[:5]


def test_the_question_kind_is_asked_with_its_own_exact_answers(parts, questions):
    found = kinds.probe_kinds(parts, "P0", questions, None, [])
    q0 = found[1].data
    np.testing.assert_array_equal(q0.query_vectors, questions["Q0"])
    np.testing.assert_allclose(q0.kth, exact_kth(parts.indexed.vectors, questions["Q0"]))
    with pytest.raises(ValueError, match="foreign"):
        kinds.probe_kinds(parts, "P0", questions, None, ["F1"])


def test_one_build_per_build_and_one_row_per_setting_and_kind(parts, questions):
    store = ExactStore(variants=("a", "b"))
    asked = kinds.probe_kinds(parts, "P0", questions, None, [])[:4]
    evidence = [["D1"], ["D2"], [], ["D3"]]
    rows = probe.probe_variant(store, parts, asked, 2, evidence, {"size": "toy"})
    assert store.builds == 2
    assert len(rows) == 16
    assert {r["recall@10"] for r in rows} == {1.0}
    assert {r["errors"] for r in rows} == {0}
    assert [len(r["per_query"]) for r in rows] == [4] * 16
    first = rows[0]
    assert (first["queries"], first["variant"], first["build"]) == ("questions/QI", "a", 0)
    assert first["evidence_recall@10"] == first["evidence_recall@10_exact"]
    assert first["per_query_evidence"][2] is None
    assert "evidence_recall@10" not in rows[3]
    assert rows[3]["per_query_evidence"] is None
    assert (rows[2]["query_variant"], rows[3]["query_variant"]) == ("QS", None)


def test_a_query_that_raises_counts_as_an_error_and_scores_zero(parts, questions):
    store = ExactStore(variants=("a",), fail_on={0})
    asked = kinds.probe_kinds(parts, "P0", questions, None, [])[3:4]
    rows = probe.probe_variant(store, parts, asked, 1, [[]] * 4, {})
    assert (rows[0]["errors"], rows[0]["per_query"][0]) == (1, 0.0)
    assert rows[0]["per_query"][1:] == [1.0, 1.0, 1.0]

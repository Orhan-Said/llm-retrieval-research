"""Rows of the embed_gap retrieval cells: the published row's fields and values,
plus the cell's own, and the reproduction row against published rows."""

import json
from pathlib import Path

import numpy as np

from lrr import run_retrieval
from lrr.corpus import Chunk
from lrr.next import common
from lrr.next.embed_gap import cells, retrieve
from lrr.next.embed_gap.settings import CELL, SHIFTED_SEARCH

SEARCH = "exact dense search with the shifted question vector"
from lrr.retrieval import methods

QUESTIONS = [
    {"id": "Q1", "type": "factoid", "subtype": "budget", "question": "Which note mentions kiwi?",
     "evidence": [["Beta"]]},
    {"id": "Q2", "type": "multi-hop", "subtype": "cause", "question": "mango root cause",
     "evidence": [["Gamma"], ["Alpha"]]},
    {"id": "Q3", "type": "unanswerable", "subtype": "none", "question": "kiwi?", "evidence": []},
]
PROVENANCE = {"chunk": [256, 32], "child": [64, 16], "questions_sha": "abc",
              "commit": "c0ffee1", "code": "k1"}
EXTRA = {"cell", "query_variant", "passage_variant", "arm", "passage_cache", "cache_hit"}
PASSAGES = ("bge-base-123.npy", True)


def test_rows_carry_the_published_fields_and_values(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path)
    for name, fn in (("dense", methods.dense), ("hybrid_rerank", methods.hybrid_rerank),
                     ("graph_expand", methods.make_graph_expand(backlinks=True))):
        published = run_retrieval.run(bench.index, name, fn, QUESTIONS, "fake", PROVENANCE)
        mine = retrieve.run_cell(bench.index, CELL["QI-P0"], name, fn, QUESTIONS, PROVENANCE,
                                 PASSAGES)
        assert [r["id"] for r in mine] == ["Q1", "Q2"]
        for old, new in zip(published, mine, strict=True):
            assert set(new) == set(old) | EXTRA
            assert {k: v for k, v in new.items() if k in old and k not in (
                "seconds", "at", "load1")} == {k: v for k, v in old.items() if k not in (
                    "seconds", "at", "load1")}
        if name == "hybrid_rerank":
            assert mine[0]["pool_chunks"] == 4
    assert "seed_recall" in mine[0] and "linked_recall" in mine[0] and "trace" in mine[0]
    assert {k: mine[0][k] for k in EXTRA} == {
        "cell": "QI-P0", "query_variant": "QI", "passage_variant": "P0", "arm": "vec",
        "passage_cache": "bge-base-123.npy", "cache_hit": True}
    assert mine[1]["recall@5"] == 1.0


def test_a_shifted_query_row_has_no_seconds(bench):
    vector = {"mango root cause": np.array([0, 0, 1, 0], dtype=np.float32),
              "Which note mentions kiwi?": np.array([1, 0, 0, 0], dtype=np.float32)}
    rows = retrieve.run_cell(bench.index, CELL["QS-P0"], "dense",
                             retrieve.shifted(vector), QUESTIONS, PROVENANCE, PASSAGES)
    assert [r["seconds"] for r in rows] == [None, None]
    assert [r["docs"][0] for r in rows] == ["Beta", "Gamma"]
    assert rows[0]["query_variant"] == "QS"
    # The shifted search is a diagnostic: its rows carry no method name.
    assert [(r["method"], r["search"]) for r in rows] == [(None, SEARCH), (None, SEARCH)]


def row(qid, recall):
    return {"id": qid, "recall@5": recall, "docs": ["A"], "seconds": 0.1, "commit": "abc1234",
            "code": "b567c34b13"}


def test_reproduction_counts_equal_and_differing_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "PUBLISHED_RETRIEVAL", tmp_path)
    old = [row("Q1", 1.0), row("Q2", 0.0)]
    (tmp_path / "vault-S__dense__bge-base.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in old))
    same = retrieve.reproduce("S", "dense", [row("Q1", 1.0), row("Q2", 0.0)])
    assert (same["compared"], same["equal"], same["reproduces"]) == (2, 2, True)
    assert (same["corpus"], same["method"], same["published_code"]) == (
        "vault-S", "dense", "b567c34b13")
    moved = retrieve.reproduce("S", "dense", [row("Q1", 0.5), row("Q2", 0.0)])
    assert (moved["equal"], moved["max_abs_diff"], moved["reproduces"]) == (1, 0.5, False)
    assert moved["differing"] == "Q1"


def test_multi_chunk_questions_are_those_whose_evidence_spans_a_long_note():
    chunks = [Chunk("A#0", "A", 0, "a", 1), Chunk("A#1", "A", 1, "b", 1),
              Chunk("B#0", "B", 0, "c", 1)]
    questions = [{"id": "Q1", "evidence": [["B"]]}, {"id": "Q2", "evidence": [["B"], ["A"]]},
                 {"id": "Q3", "evidence": []}]
    assert retrieve.multi_chunk_ids(chunks, questions) == ["Q2"]


def test_cells_run_grouped_by_model_so_two_models_stay_loaded():
    order = [c.name for c in retrieve.ordered(list(CELL.values()), "XL")]
    assert order == ["QI-P0", "QI-PH", "QI-PHm", "QI-PH-all", "QS-P0", "QS-PH",
                     "Q0-P0", "Q0-PH", "E-QP"]
    assert [c.name for c in retrieve.ordered(list(CELL.values()), "S")] == [
        "QI-P0", "QI-PH", "Q0-P0", "Q0-PH", "E-QP"]
    assert cells.model_of(CELL["E-QP"]) == "e5-base"


def test_run_size_assembles_every_cell_from_the_vectors_it_was_given(bench, monkeypatch):
    """PHm comes from P0 and PH without its own embedding, QS from vectors keyed by
    text, and every cell gets its own file, the diagnostic one without a method."""
    vectors = bench.index.vectors
    asked: list[str] = []
    shifted_from: list[tuple[list[str], bool]] = []
    written: dict[str, list[dict]] = {}

    def passage_vectors(docs, chunks, rule, write):
        asked.append(rule)
        return vectors[:, ::-1].copy(), f"{rule}.npy", False

    def embed_cached(texts, name, query, write):
        shifted_from.append((list(texts), query))
        return np.eye(len(texts), 4, dtype=np.float32), "q.npy", True

    monkeypatch.setattr(retrieve, "base_index", lambda corpus, write: bench.index)
    monkeypatch.setattr(retrieve, "load_questions", lambda corpus: QUESTIONS)
    monkeypatch.setattr(retrieve, "questions_sha", lambda corpus: "abc")
    monkeypatch.setattr(retrieve, "passage_vectors", passage_vectors)
    monkeypatch.setattr(retrieve, "embed_cached", embed_cached)
    monkeypatch.setattr(retrieve, "cache_file", lambda texts, name, query: Path("p0.npy"))
    monkeypatch.setattr(common, "write_rows",
                        lambda slug, name, rows: written.setdefault(name, rows))
    chosen = [CELL[n] for n in ("E-QP", "QS-P0", "QI-PHm", "QI-P0")]
    rows = retrieve.run_size("XL", chosen, PROVENANCE)
    assert asked == ["PH", "EP"]
    assert shifted_from == [([q["question"] for q in QUESTIONS], True)]
    # The e5 cell was given first and runs last: cells are grouped by query model.
    assert list(written) == [
        "multichunk__vault-XL",
        f"retrieval__vault-XL__QS-P0__{SHIFTED_SEARCH}",
        "retrieval__vault-XL__QI-PHm__dense", "retrieval__vault-XL__QI-PHm__hybrid_rerank",
        "retrieval__vault-XL__QI-PHm__graph_expand",
        "retrieval__vault-XL__QI-P0__dense", "retrieval__vault-XL__QI-P0__hybrid_rerank",
        "retrieval__vault-XL__QI-P0__graph_expand",
        "retrieval__vault-XL__E-QP__dense", "retrieval__vault-XL__E-QP__hybrid_rerank",
        "retrieval__vault-XL__E-QP__graph_expand"]
    phm = written["retrieval__vault-XL__QI-PHm__dense"][0]
    # Every toy chunk is the first of its note, so PHm keeps the P0 vectors and P0's name.
    assert (phm["passage_cache"], phm["cache_hit"]) == ("p0.npy|PH.npy", False)
    assert phm["docs"] == written["retrieval__vault-XL__QI-P0__dense"][0]["docs"]
    e5 = written["retrieval__vault-XL__E-QP__dense"][0]
    assert (e5["embedder"], e5["passage_cache"]) == ("e5-base", "EP.npy")
    assert len(rows) == 2 * 10

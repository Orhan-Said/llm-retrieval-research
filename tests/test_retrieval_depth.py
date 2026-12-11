"""Depth cut-offs, de-duplication and rerank pool sizes on a corpus with more than ten
notes, where two notes have several chunks (see `toy.make_deep_index`)."""

import numpy as np
import pytest
from toy import deep_embed, make_deep_index

from lrr import run_retrieval
from lrr.corpus import Chunk
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_fts
from lrr.retrieval.methods import Retrieved

TOP_TEN = ["N01", "N02", "N03", "N04", "N05", "N06", "N07", "N08", "N09", "N10"]


class RecordingRerank:
    """Stands in for the cross-encoder: keeps the order it was given."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def __call__(self, _query, passages):
        self.sizes.append(len(passages))
        return -np.arange(len(passages), dtype=np.float32)


@pytest.fixture
def deep(monkeypatch):
    monkeypatch.setattr(methods, "embed", deep_embed)
    return make_deep_index()


def test_dense_returns_ten_notes_with_each_note_ranked_once(deep):
    result = methods.dense(deep, "kiwi")
    assert result.docs == TOP_TEN
    assert result.context_docs == ["N01", "N01", "N02", "N03", "N01"]


def test_bm25_fetches_enough_chunks_to_fill_ten_distinct_notes(deep):
    docs = methods.bm25(deep, "kiwi").docs
    assert len(docs) == 10
    assert len(set(docs)) == 10


def test_scores_cut_off_at_each_depth():
    twelve = [f"N{i:02}" for i in range(1, 13)]
    at_eight = run_retrieval.score(Retrieved(twelve, []), [["N08"]])
    assert (at_eight["recall@5"], at_eight["recall@10"]) == (0.0, 1.0)
    at_eleven = run_retrieval.score(Retrieved(twelve, []), [["N11"]])
    assert (at_eleven["recall@10"], at_eleven["ndcg@10"]) == (0.0, 0.0)


def test_the_row_scores_the_notes_the_generator_is_shown(deep, tmp_path, monkeypatch):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path)
    questions = [{"id": "Q1", "type": "multi-hop", "subtype": "x", "question": "kiwi",
                  "evidence": [["N02"], ["N04"]]}]
    row = run_retrieval.run(deep, "dense", methods.dense, questions, "fake")[0]
    # The top five chunks come from three notes; N04 ranks fourth among notes but its
    # chunk is sixth, so the generator never sees it.
    assert row["context_docs"] == ["N01", "N02", "N03"]
    assert (row["recall@5"], row["complete@5"]) == (1.0, 1.0)
    assert (row["shown_recall@5"], row["shown_complete@5"]) == (0.5, 0.0)


def test_hybrid_rerank_reranks_the_pool_it_is_given(deep, monkeypatch):
    recorder = RecordingRerank()
    monkeypatch.setattr(methods, "rerank", recorder)
    methods.hybrid_rerank(deep, "kiwi")
    methods.make_hybrid_rerank(pool=4)(deep, "kiwi")
    assert recorder.sizes == [16, 4]  # all 16 chunks fit in the default pool of 30


def test_the_matched_pool_control_reranks_eighty_fused_chunks(monkeypatch):
    # A pool of 30 from each first-stage ranker could never yield 80 candidates, so
    # the control must widen the first stage as well.
    chunks = [Chunk(f"D{i:03}#0", f"D{i:03}", 0, f"kiwi note {i}", 5) for i in range(100)]
    scores = np.linspace(0.99, 0.01, 100)
    vectors = np.stack([scores, np.sqrt(1 - scores**2)], axis=1).astype(np.float32)
    index = Index("wide", {c.doc: "" for c in chunks}, chunks, vectors, "fake",
                  build_fts(chunks), None, {c.doc: [i] for i, c in enumerate(chunks)})
    monkeypatch.setattr(methods, "embed", deep_embed)
    recorder = RecordingRerank()
    monkeypatch.setattr(methods, "rerank", recorder)
    methods.hybrid_rerank(index, "kiwi")
    result = methods.hybrid_rerank_p80(index, "kiwi")
    assert recorder.sizes == [30, 80]
    assert result.trace["candidates"] == 80
    assert len(result.trace["pool"]) == 80  # one chunk a note here, so 80 notes


def test_the_matched_pool_control_is_offered_for_every_corpus():
    assert sorted(run_retrieval.registry("musique", "bge-base")) == [
        "bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_p80", "parent_doc"]
    assert "hybrid_rerank_p80" in run_retrieval.registry("vault-S", "bge-base")

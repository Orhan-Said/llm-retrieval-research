"""Retrieval methods on a four-note toy vault with hand-made vectors (no model download)."""

import numpy as np
import pytest

from lrr.corpus import Chunk, chunk_documents
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_fts, query_terms
from lrr.vault.parse import load_vault

NOTES = {
    "Alpha": "---\ntype: project\n---\n\n# Alpha\n\nAlpha depends on [[Gamma]]. Budget kiwi.",
    "Beta": "---\ntype: project\n---\n\n# Beta\n\nBeta is about bananas and kiwi kiwi.",
    "Gamma": "---\ntype: incident\n---\n\n# Gamma\n\nRoot cause was a mango shortage.",
    "Delta": "---\ntype: person\n---\n\n# Delta\n\nDelta wrote about [[Alpha]].",
}
# One axis per fruit-ish topic: kiwi, banana, mango, other.
VECTORS = {"Alpha": [0.6, 0, 0, 0.8], "Beta": [0.8, 0.6, 0, 0], "Gamma": [0, 0, 1, 0],
           "Delta": [0, 0, 0, 1]}
QUERIES = {"kiwi": [1, 0, 0, 0], "mango": [0, 0, 1, 0], "Alpha": [0.6, 0, 0, 0.8]}


@pytest.fixture
def index(tmp_path, monkeypatch):
    for title, text in NOTES.items():
        (tmp_path / f"{title}.md").write_text(text)
    chunks = [Chunk(f"{t}#0", t, 0, text, 20) for t, text in NOTES.items()]
    vectors = np.array([VECTORS[c.doc] for c in chunks], dtype=np.float32)
    monkeypatch.setattr(methods, "embed", lambda texts, *a, **k: np.array(
        [QUERIES[next(w for w in QUERIES if w in texts[0])]], dtype=np.float32))
    monkeypatch.setattr(methods, "rerank", lambda q, passages: np.array(
        [float("mango" in p) for p in passages], dtype=np.float32))
    return Index("toy", NOTES, chunks, vectors, "fake", build_fts(chunks),
                 load_vault(tmp_path), {c.doc: [i] for i, c in enumerate(chunks)})


def test_bm25_ranks_the_note_with_more_matches_first(index):
    assert methods.bm25(index, "kiwi").docs[:2] == ["Beta", "Alpha"]


def test_bm25_ignores_punctuation_that_would_break_an_fts_query(index):
    assert methods.bm25(index, 'what "kiwi"? (really) -- AND OR').docs[0] == "Beta"


def test_dense_ranks_by_dot_product(index):
    assert methods.dense(index, "kiwi").docs == ["Beta", "Alpha", "Gamma", "Delta"]
    assert methods.dense(index, "mango").docs[0] == "Gamma"


def test_rrf_rewards_items_ranked_high_in_both_lists():
    fused = methods.rrf([[1, 2, 3], [3, 1, 4]])
    assert [item for item, _ in fused] == [1, 3, 2, 4]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_hybrid_rerank_puts_the_reranker_favourite_first(index):
    assert methods.hybrid_rerank(index, "kiwi mango").docs[0] == "Gamma"


def test_parent_doc_returns_whole_notes(index):
    result = methods.make_parent_doc(index)(index, "mango", k=1)
    assert result.docs[0] == "Gamma"
    assert result.contexts == [f"[Gamma]\n{NOTES['Gamma']}"]


def test_graph_expand_reaches_a_note_only_through_a_link(index):
    plain = methods.hybrid(index, "Alpha", k=1)
    assert "mango" not in plain.contexts[0]
    expanded = methods.make_graph_expand(seeds=1)(index, "Alpha", k=1)
    assert expanded.docs[0] == "Gamma"  # Alpha links to Gamma; the reranker prefers it
    assert expanded.trace["seeds"] == ["Alpha"]


def test_graph_expand_backlinks_can_be_switched_off(index):
    with_back = methods.make_graph_expand(seeds=1, backlinks=True)(index, "Alpha")
    without = methods.make_graph_expand(seeds=1, backlinks=False)(index, "Alpha")
    assert "Delta" in with_back.docs  # Delta links to Alpha
    assert "Delta" not in without.docs


def test_graph_ppr_spreads_score_to_linked_notes_only(index):
    result = methods.make_graph_ppr(seeds=1)(index, "Alpha")
    assert result.docs[0] == "Alpha"
    assert set(result.docs[1:3]) == {"Gamma", "Delta"}
    assert result.docs[3] == "Beta"  # not linked to anything


def test_chunker_respects_the_token_limit():
    chunks = chunk_documents({"doc": "word " * 1000}, size=64, overlap=8)
    assert len(chunks) > 10
    assert max(c.tokens for c in chunks) <= 64
    assert [c.position for c in chunks] == list(range(len(chunks)))


def small_index(texts: dict[str, str]) -> Index:
    chunks = [Chunk(f"{t}#0", t, 0, text, 5) for t, text in texts.items()]
    vectors = np.zeros((len(chunks), 4), dtype=np.float32)
    return Index("tiny", texts, chunks, vectors, "fake", build_fts(chunks), None,
                 {c.doc: [i] for i, c in enumerate(chunks)})


def test_query_words_are_split_where_the_fts5_tokenizer_splits_them():
    # unicode61 keeps letters, digits and combining marks together and folds the
    # accents itself, so the query side must not cut 'Cái' into 'C' and 'i'.
    assert query_terms("Where is the Cái River's x²_y?") == [
        "where", "is", "the", "cái", "river", "s", "x²", "y"]
    assert query_terms("Cái") == ["cái"]
    assert query_terms('what "kiwi"? -- AND') == ["what", "kiwi", "and"]


def test_bm25_finds_an_indexed_accented_word():
    index = small_index({"Mekong": "The Cái River joins the delta.",
                         "Other": "A river with no accent."})
    assert methods.bm25(index, "Cái").docs == ["Mekong"]
    assert methods.bm25(index, "Cái").docs == ["Mekong"]  # decomposed accent
    assert methods.bm25(index, "cai").docs == ["Mekong"]


class CountingEmbed:
    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def __call__(self, texts, *args, **kwargs):
        self.calls += 1
        return self.inner(texts, *args, **kwargs)


@pytest.mark.parametrize(("method", "expected"), [
    (methods.bm25, 0), (methods.dense, 1), (methods.hybrid, 1), (methods.hybrid_rerank, 1),
    (methods.make_graph_expand(seeds=1), 1), (methods.make_graph_ppr(seeds=1), 1)])
def test_each_method_embeds_the_question_at_most_once(index, monkeypatch, method, expected):
    counter = CountingEmbed(methods.embed)
    monkeypatch.setattr(methods, "embed", counter)
    method(index, "Alpha")
    assert counter.calls == expected


def test_the_link_graph_is_cached_on_its_index_not_on_a_reusable_id(index, tmp_path,
                                                                    monkeypatch):
    # Python reuses the id of a freed object. Pretend every index has the same id,
    # as two indexes built one after the other in one process can.
    monkeypatch.setattr(methods, "id", lambda _obj: 7, raising=False)
    first = methods.make_graph_ppr(seeds=1)(index, "Alpha")
    assert set(first.docs[1:3]) == {"Gamma", "Delta"}
    other = tmp_path / "other"
    other.mkdir()
    relinked = {**NOTES, "Alpha": NOTES["Alpha"].replace("[[Gamma]]", "Gamma"),
                "Delta": NOTES["Delta"].replace("[[Alpha]]", "Alpha"),
                "Beta": NOTES["Beta"] + " See [[Alpha]]."}
    for title, text in relinked.items():
        (other / f"{title}.md").write_text(text)
    second = Index("toy2", relinked, index.chunks, index.vectors, "fake", index.fts,
                   load_vault(other), index.by_doc)
    assert methods.make_graph_ppr(seeds=1)(second, "Alpha").docs[:2] == ["Alpha", "Beta"]

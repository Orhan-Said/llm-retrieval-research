"""The shared first stage and the four new methods on the toy vault
(lrr.next.link_rank.methods). The conftest `bench` fixture stands in for the embedder
and for graph_expand's reranker; `gamma_logits` stands in for the cross-encoder logits."""

import pytest
from next_link_rank_toy import gamma_logits
from toy import NOTES

from lrr.next.link_rank import methods as link
from lrr.retrieval import methods


@pytest.fixture
def index(bench, monkeypatch):
    monkeypatch.setattr(link, "logits", gamma_logits)
    return bench.index


def test_expand_is_graph_expands_first_stage(index):
    found = link.expand(index, "Alpha", seeds=1)
    assert found == link.Expansion(("Alpha",), ("Alpha", "Delta", "Gamma"), (0, 3, 2))
    assert methods.make_graph_expand(seeds=1)(index, "Alpha").trace["linked"] == [
        "Alpha", "Delta", "Gamma"]


def test_graph_expand_with_the_stand_in_reranker(index):
    assert methods.make_graph_expand(seeds=1)(index, "Alpha").docs == [
        "Gamma", "Alpha", "Delta"]


def test_link_context_shows_the_sentence_of_the_linking_seed(index):
    result = link.make_link_context(seeds=1)(index, "Alpha")
    assert result.docs == ["Alpha", "Gamma", "Delta"]
    assert result.trace["prefixes"] == {"Delta": "[Alpha] lead: '[[Delta]]'",
                                        "Gamma": "[Alpha] Alpha depends on [[Gamma]]."}
    assert result.trace["logits"] == [1.0, 0.0, 1.0]
    assert result.trace["chunks"] == ["Alpha#0", "Delta#0", "Gamma#0"]
    assert result.trace["chunk_docs"] == ["Alpha", "Delta", "Gamma"]
    assert result.trace["sources"] == {"Delta": [["Alpha", "out"]],
                                       "Gamma": [["Alpha", "out"]]}
    assert result.trace["reranker_input"] == "context"
    assert result.trace["candidates"] == 3
    assert result.trace["_inputs"][1] == "[Alpha] lead: '[[Delta]]'\n\n" + NOTES["Delta"]
    assert sorted(result.trace["ms"]) == ["context", "order", "rerank", "seeds"]


def test_link_title_shows_only_the_linking_notes_title(index):
    result = link.make_link_context(title_only=True, seeds=1)(index, "Alpha")
    assert result.trace["prefixes"] == {"Delta": "[Alpha]", "Gamma": "[Alpha]"}
    assert result.trace["reranker_input"] == "title"
    assert result.trace["logits"] == [1.0, 0.0, 0.0]
    assert result.docs == ["Alpha", "Delta", "Gamma"]


def test_the_generator_still_gets_plain_chunks(index):
    result = link.make_link_context(seeds=1)(index, "Alpha")
    assert result.contexts[0] == "[Alpha]\n" + NOTES["Alpha"]
    assert result.contexts[1] == "[Gamma]\n" + NOTES["Gamma"]


@pytest.mark.parametrize(("beta", "docs"), [
    (0.0, ["Alpha", "Delta", "Gamma"]), (1.0, ["Alpha", "Delta", "Gamma"]),
    (3.0, ["Delta", "Gamma", "Alpha"])])
def test_link_bonus_lifts_the_notes_the_top_note_links(index, beta, docs):
    result = link.make_link_bonus(beta=beta, seeds=1)(index, "Alpha")
    assert result.trace["logits"] == [1.0, 0.0, 0.0]
    assert result.docs == docs
    assert result.trace["boosted"] == ["Delta", "Gamma"]
    assert result.trace["bonus"] == {"top": 1, "beta": beta, "scale": "pool z, ddof 0"}
    assert result.trace["reranker_input"] == "plain"
    assert "prefixes" not in result.trace


def test_link_both_scores_the_context_inputs_before_the_bonus(index):
    result = link.make_link_bonus(context=True, beta=3.0, seeds=1)(index, "Alpha")
    # Context logits [1, 0, 1]: Alpha and Gamma tie on top, Alpha first by pool order.
    assert result.trace["logits"] == [1.0, 0.0, 1.0]
    assert result.trace["reranker_input"] == "context"
    assert result.trace["boosted"] == ["Delta", "Gamma"]
    assert result.docs == ["Gamma", "Delta", "Alpha"]


def test_the_registry_holds_the_references_unchanged_and_four_new_methods():
    names = link.registry("vault-S")
    assert list(names) == ["hybrid_rerank", "graph_expand", "link_context", "link_title",
                           "link_bonus", "link_both"]
    assert names["hybrid_rerank"]() is methods.hybrid_rerank


def test_depth_only_truncates_a_new_methods_order(index):
    method = link.make_link_context(seeds=1)
    assert method(index, "Alpha", 5, 1).docs == ["Alpha"]
    assert method(index, "Alpha", 5, 10000).docs == ["Alpha", "Gamma", "Delta"]

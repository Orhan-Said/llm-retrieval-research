"""Ranks, groups, one quality row, the sweep rows and the stage recorder of the
link_rank runner (lrr.next.link_rank.ranks, run, sweep, timing)."""

import hashlib

import pytest
from next_link_rank_toy import V1, gamma_logits, word_tokens
from toy import NOTES

from lrr.next.link_rank import methods as link
from lrr.next.link_rank import ranks, run, sweep, timing
from lrr.retrieval import latency
from lrr.retrieval.methods import Retrieved

ALIAS = {"id": "L1", "type": "link-following", "subtype": "alias/incident.resolved_by",
         "question": "Alpha", "evidence": [["Alpha"], ["Gamma"]]}
FACTOID = {"id": "F1", "type": "factoid", "subtype": "office", "question": "Alpha",
           "evidence": [["Gamma"]]}
BASE = {"corpus": "vault-S", "vault_sha": "abc", **V1}


@pytest.fixture
def index(bench, monkeypatch):
    monkeypatch.setattr(link, "logits", gamma_logits)
    monkeypatch.setattr(run, "pair_tokens", word_tokens)
    return bench.index


def test_evidence_ranks_take_the_best_note_of_each_group():
    assert ranks.evidence_ranks(["A", "B", "C"], [["C"], ["A", "Z"]]) == [3, 1]
    assert ranks.evidence_ranks(["A"], [["C"]]) == [None]
    assert ranks.complete_rank([3, 1]) == 3
    assert ranks.complete_rank([3, None]) is None


def test_two_note_ranks_of_an_alias_question():
    question = {**ALIAS, "evidence": [["J"], ["X"]]}
    assert ranks.two_note_ranks(question, ["J", "Q", "X"]) == {
        "start_rank": 1, "answer_rank": 3, "answer_rr": 1 / 3}
    assert ranks.two_note_ranks(question, ["J"]) == {
        "start_rank": 1, "answer_rank": None, "answer_rr": 0.0}
    assert ranks.two_note_ranks(FACTOID, ["Gamma"]) == {
        "start_rank": None, "answer_rank": None, "answer_rr": None}


def test_groups_put_every_question_but_alias_in_not_alias():
    def row(kind, subtype):
        return {"corpus": "vault-S", "type": kind, "subtype": subtype}
    assert ranks.groups(row("factoid", "office")) == ["all", "factoid", "not-alias"]
    assert ranks.groups(row("link-following", "alias/incident.resolved_by")) == [
        "all", "link-following", "link-following/alias"]
    assert ranks.groups(row("link-following", "backlink/mentor")) == [
        "all", "link-following", "link-following/backlink", "not-alias"]


def test_a_quality_row_of_a_new_method(index):
    found = run.answer(index, "link_context", link.make_link_context(seeds=1), FACTOID, BASE)
    texts = [NOTES["Alpha"], "[Alpha] lead: '[[Delta]]'\n\n" + NOTES["Delta"],
             "[Alpha] Alpha depends on [[Gamma]].\n\n" + NOTES["Gamma"]]
    assert found["docs"] == ["Alpha", "Gamma", "Delta"]
    assert found["ranked_notes"] == ["Alpha", "Gamma", "Delta"]
    assert "_inputs" not in found["trace"]
    assert found["trace"]["candidates"] == 3
    assert found["pool_chunks"] == 3
    assert found["recall@1"] == 0.0
    assert found["recall@3"] == 1.0
    assert found["evidence_ranks"] == [2]
    assert found["complete_rank"] == 2
    assert found["answer_rank"] is None
    assert found["prefixed_chunks"] == 2
    assert found["reranker_pairs"] == 3
    assert found["reranker_tokens"] == sum(1 + len(t.split()) for t in texts)
    assert found["reranker_truncated"] == 0
    assert found["trace"]["input_sha"] == hashlib.sha256(
        "\x1f".join(texts).encode()).hexdigest()
    assert found["trace"]["top_links"] == {"Alpha": ["Delta", "Gamma"], "Gamma": [],
                                           "Delta": ["Alpha"]}
    assert found["vault_sha"] == "abc"
    assert found["code"] == V1["code"]


def test_a_quality_row_of_a_reference_records_its_candidates(index):
    graph_expand = link.registry("vault-S")["graph_expand"]()
    found = run.answer(index, "graph_expand", graph_expand, ALIAS, BASE)
    # Seeds by fused score: Alpha and Delta match "alpha" in both rankers, then Beta
    # and Gamma by vector. The stand-in reranker puts Gamma (mango) first.
    assert found["trace"]["chunks"] == ["Alpha#0", "Delta#0", "Beta#0", "Gamma#0"]
    assert found["reranker_pairs"] == 4
    assert found["prefixed_chunks"] == 0
    assert found["ranked_notes"] == ["Gamma", "Alpha", "Delta", "Beta"]
    assert (found["start_rank"], found["answer_rank"], found["answer_rr"]) == (2, 1, 1.0)


def test_a_long_pair_is_counted_as_truncated(index, monkeypatch):
    monkeypatch.setattr(run, "pair_tokens", lambda _q, texts: [600] * len(texts))
    found = run.answer(index, "link_context", link.make_link_context(seeds=1), FACTOID, BASE)
    assert found["reranker_truncated"] == 3
    assert found["reranker_tokens"] == 1800


def test_the_sweep_has_twelve_cells_per_question(index):
    bonus = [run.answer(index, "link_bonus", link.make_link_bonus(seeds=1), FACTOID, BASE)]
    both = [run.answer(index, "link_both", link.make_link_bonus(context=True, seeds=1),
                       FACTOID, BASE)]
    rows = sweep.sweep_rows(bonus, both, [FACTOID], BASE)
    assert {r["method"] for r in rows} == {
        "sweep/plain/top1/beta0.5", "sweep/plain/top1/beta1.0", "sweep/plain/top1/beta2.0",
        "sweep/plain/top3/beta0.5", "sweep/plain/top3/beta1.0", "sweep/plain/top3/beta2.0",
        "sweep/context/top1/beta0.5", "sweep/context/top1/beta1.0",
        "sweep/context/top1/beta2.0", "sweep/context/top3/beta0.5",
        "sweep/context/top3/beta1.0", "sweep/context/top3/beta2.0"}
    assert len(rows) == 12
    primary = [r for r in rows if r["primary"]]
    assert [(r["scores"], r["top"], r["beta"]) for r in primary] == [
        ("plain", 1, 1.0), ("context", 1, 1.0)]
    assert primary[0]["docs"] == bonus[0]["docs"]
    assert primary[1]["docs"] == both[0]["docs"]
    assert "trace" not in primary[0]


def stand_in(trace):
    def retrieve(_index, _question, k=5, depth=10):
        return Retrieved(["A"], ["a"], trace={**trace, "_inputs": ["x"]})
    return retrieve


def test_the_recorder_counts_rounds_per_method_and_question():
    questions = [{"id": "Q1", "question": "one"}, {"id": "Q2", "question": "two"}]
    wrapped, records = timing.recorder(
        {"a": stand_in({"ms": {"rerank": 1.0}}), "b": stand_in({})}, questions)
    for round_ in (0, 1):
        latency.measure_round(None, wrapped, questions, round_, lambda: 0.0)
    assert [r["round"] for r in records] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [(r["method"], r["id"]) for r in records[:4]] == [
        ("a", "Q1"), ("b", "Q1"), ("b", "Q2"), ("a", "Q2")]
    assert records[0]["ms"] == {"rerank": 1.0}
    assert records[1]["ms"] is None


def test_a_failed_call_keeps_its_round_so_later_rounds_stay_aligned():
    calls = []

    def flaky(_index, question, k=5, depth=10):
        calls.append(question)
        if len(calls) == 2:
            raise RuntimeError("the reranker failed")
        return Retrieved(["A"], ["a"], trace={"ms": {"rerank": 1.0}, "_inputs": ["x"]})

    questions = [{"id": "Q1", "question": "one"}]
    wrapped, records = timing.recorder({"a": flaky}, questions)
    for round_ in (0, 1, 2):
        latency.measure_round(None, wrapped, questions, round_, lambda: 0.0)
    assert [(r["round"], r["ms"]) for r in records] == [
        (0, {"rerank": 1.0}), (1, None), (2, {"rerank": 1.0})]

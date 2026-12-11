"""The quality and sweep tables, the loading of runs, the choice of trial questions, a
reference's quality row and the latency correctness rows of link_rank, on hand-made
rows and the toy vault (lrr.next.link_rank.tables, summary, run, timing)."""

import pytest
from next_link_rank_toy import V1, gamma_logits, row, word_tokens

from lrr.next import common
from lrr.next.link_rank import methods as link
from lrr.next.link_rank import run, summary, tables, timing
from lrr.next.link_rank.settings import METHODS, SLUG
from lrr.retrieval.methods import Retrieved

ALIAS = {"type": "link-following", "subtype": "alias/incident.resolved_by",
         "evidence": [["J"], ["X"]]}


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")


def quality_row(qid, recall, answer_rank=None, answer_rr=None, truncated=0, kind=ALIAS):
    metrics = {m: recall for m in tables.QUALITY_METRICS}
    return row(qid, kind["type"], kind["subtype"], V1, evidence=kind.get("evidence"),
               answer_rank=answer_rank, answer_rr=answer_rr, prefixed_chunks=2 * len(qid),
               reranker_tokens=100, reranker_truncated=truncated, **metrics)


def test_the_quality_table_of_one_method():
    rows = [quality_row("L1", 1.0, 2, 0.5, truncated=1),
            quality_row("L2", 0.0, None, 0.0, truncated=2),
            quality_row("F1", 1.0, kind={"type": "factoid", "subtype": "office"})]
    found = {r["questions"]: r for r in tables.quality_table({"vault-S": {"x": rows}})}
    assert set(found) == {"all", "link-following", tables.ALIAS, "factoid", "not-alias"}
    alias = found[tables.ALIAS]
    assert (alias["n"], alias["recall@5"], alias["recall@5_interval"]) == (2, 0.5, "wilson")
    # Wilson at 1 of 2, z 1.959964: centre 0.5, half width 0.4054693.
    assert (alias["recall@5_low"], alias["recall@5_high"]) == (0.094531, 0.905469)
    assert (alias["answer_in_pool"], alias["answer_not_in_pool"], alias["answer_top5"],
            alias["answer_rank_median"], alias["answer_rr"]) == (1, 1, 1, 2, 0.25)
    assert (alias["reranker_truncated"], alias["prefixed_chunks_median"]) == (3, 4)
    factoid = found["factoid"]
    assert (factoid["n"], factoid["answer_in_pool"], factoid["answer_rr"]) == (1, None, None)
    assert found["all"]["reranker_truncated"] == 3
    assert found["all"]["code"] == V1["code"]


def method_rows(recalls):
    return [row(f"F{i}", "factoid", "office", V1, **{"recall@5": r})
            for i, r in enumerate(recalls)]


def sweep_cell(scores, recalls):
    return [{**r, "method": f"sweep/{scores}/top1/beta1.0", "scores": scores, "top": 1,
             "beta": 1.0, "primary": True} for r in method_rows(recalls)]


def test_the_sweep_table_holds_context_cells_against_link_context_too(scratch):
    common.write_rows(SLUG, "vault-S__sweep__bge-base",
                      sweep_cell("plain", [1.0, 1.0, 0.0]) + sweep_cell("context",
                                                                        [1.0, 0.0, 0.0]))
    runs = {"vault-S": {"graph_expand": method_rows([0.0, 1.0, 0.0]),
                        "link_context": method_rows([1.0, 1.0, 0.0])}}
    found = {(r["scores"], r["baseline"], r["questions"]): r
             for r in summary.sweep_table(runs)}
    assert set(found) == {("plain", "graph_expand", "all"),
                          ("plain", "graph_expand", "not-alias"),
                          ("context", "graph_expand", "all"),
                          ("context", "graph_expand", "not-alias"),
                          ("context", "link_context", "all"),
                          ("context", "link_context", "not-alias")}
    plain = found[("plain", "graph_expand", "all")]
    assert (plain["n"], plain["recall@5"], plain["diff"], plain["ahead"],
            plain["behind"]) == (3, 0.666667, 0.333333, 1, 0)
    context = found[("context", "link_context", "all")]
    assert (context["diff"], context["ahead"], context["behind"]) == (-0.333333, 0, 1)
    against_ge = found[("context", "graph_expand", "all")]
    assert (against_ge["diff"], against_ge["differing"], against_ge["ahead"]) == (0.0, 2, 1)


def test_runs_with_some_method_files_but_not_all_are_refused(scratch):
    for method in METHODS:
        common.write_rows(SLUG, f"vault-L__{method}__bge-base", method_rows([1.0]))
    assert list(summary.load_runs()) == ["vault-L"]
    common.write_rows(SLUG, "vault-S__link_context__bge-base", method_rows([1.0]))
    with pytest.raises(FileNotFoundError, match="vault-S: rows for link_context only"):
        summary.load_runs()


QUESTIONS = [{"id": "Q1", "evidence": [["A"]]}, {"id": "Q2", "evidence": []},
             {"id": "Q3", "evidence": [["B"]]}, {"id": "Q4", "evidence": [["C"]]}]


def test_a_trial_picks_answerable_questions_in_file_order():
    assert [q["id"] for q in run.pick(QUESTIONS, None, None)] == ["Q1", "Q3", "Q4"]
    assert [q["id"] for q in run.pick(QUESTIONS, 2, None)] == ["Q1", "Q3"]
    assert [q["id"] for q in run.pick(QUESTIONS, None, ["Q4", "Q1"])] == ["Q1", "Q4"]
    with pytest.raises(ValueError, match="not answerable question ids: Q2, Q9"):
        run.pick(QUESTIONS, None, ["Q2", "Q9"])


@pytest.fixture
def index(bench, monkeypatch):
    monkeypatch.setattr(link, "logits", gamma_logits)
    monkeypatch.setattr(run, "pair_tokens", word_tokens)
    return bench.index


FACTOID = {"id": "F1", "type": "factoid", "subtype": "office", "question": "Alpha",
           "evidence": [["Gamma"]]}


def test_a_quality_row_of_hybrid_rerank_records_its_fused_candidates(index):
    hybrid = link.registry("vault-S")["hybrid_rerank"]()
    found = run.answer(index, "hybrid_rerank", hybrid, FACTOID, dict(V1))
    # Fused order: Alpha and Delta match "alpha" in both rankers, then Beta and Gamma.
    assert found["trace"]["chunks"] == ["Alpha#0", "Delta#0", "Beta#0", "Gamma#0"]
    assert (found["reranker_pairs"], found["prefixed_chunks"]) == (4, 0)
    # The stand-in reranker of the conftest puts the mango note first.
    assert found["ranked_notes"][0] == "Gamma"
    assert found["evidence_ranks"] == [1]


def test_candidates_that_do_not_give_the_reranked_pool_are_refused(index, monkeypatch):
    hybrid = link.registry("vault-S")["hybrid_rerank"]()
    monkeypatch.setattr(run, "reference_chunks", lambda _index, _name, _question: [2])
    with pytest.raises(ValueError, match="do not give the pool it reranked"):
        run.answer(index, "hybrid_rerank", hybrid, FACTOID, dict(V1))


def test_latency_correctness_holds_the_sampled_docs_against_the_disk(scratch, bench):
    # The toy index's corpus is "toy", so its rows on disk are named after it.
    common.write_rows(SLUG, "toy__graph_expand__bge-base", [
        row("Q1", "factoid", "office", V1, docs=["A", "B"]),
        row("Q2", "factoid", "office", V1, docs=["B", "A"])])

    def retrieve(_index, _question, k=5, depth=10):
        return Retrieved(["A", "B"], [])

    sample = [{"id": f"Q{i}", "question": f"q{i}"} for i in (1, 2, 3)]
    [found] = timing.correctness(bench.index, sample, {"graph_expand": retrieve},
                                 V1["code"])
    assert (found["method"], found["n"], found["passed"], found["differing"],
            found["sampled"], found["comparable"]) == ("graph_expand", 2, 1, "Q2", 3, True)

"""What the reranker was offered: the notes in each rerank method's candidate pool, and
for link expansion the seed notes and the notes one link away. A final score below the
pool's coverage is the reranker's doing; a pool that lacks the evidence is the first
stage's."""

import pytest
from test_retrieval import index  # noqa: F401  (the four-note vault fixture)

from lrr import run_retrieval, summary
from lrr.retrieval import methods
from lrr.retrieval.methods import Retrieved


def test_link_expansion_records_its_seeds_the_linked_notes_and_the_pool(index):  # noqa: F811
    trace = methods.make_graph_expand(seeds=1)(index, "Alpha").trace
    # Alpha links to Gamma, and Delta links to Alpha
    assert trace["seeds"] == ["Alpha"]
    assert trace["linked"] == ["Alpha", "Gamma", "Delta"]
    assert trace["pool"] == ["Alpha", "Gamma", "Delta"]
    assert trace["candidates"] == 3


def test_the_budget_cuts_the_pool_but_not_the_list_of_linked_notes(index):  # noqa: F811
    trace = methods.make_graph_expand(seeds=1, budget=2)(index, "Alpha").trace
    assert trace["linked"] == ["Alpha", "Gamma", "Delta"]
    assert trace["pool"] == ["Alpha", "Gamma"]
    assert trace["candidates"] == 2


def test_without_backlinks_the_note_that_links_in_is_not_reached(index):  # noqa: F811
    trace = methods.make_graph_expand(seeds=1, backlinks=False)(index, "Alpha").trace
    assert trace["linked"] == ["Alpha", "Gamma"]


def test_the_reranker_methods_record_the_notes_in_their_pool(index):  # noqa: F811
    # "mango" matches Gamma by keyword; the query vector ranks Gamma first and the
    # other three notes after it, so the fused pool holds all four, Gamma first.
    trace = methods.hybrid_rerank(index, "mango").trace
    assert trace["pool"][0] == "Gamma"
    assert sorted(trace["pool"]) == ["Alpha", "Beta", "Delta", "Gamma"]
    assert trace["candidates"] == 4


def test_pool_coverage_is_scored_per_evidence_group():
    result = Retrieved(["A"], [], trace={"seeds": ["A"], "linked": ["A", "B", "C"],
                                         "pool": ["A", "B"], "candidates": 7})
    evidence = [["B"], ["C", "X"], ["Z"]]
    assert run_retrieval.pool(result, evidence) == {
        "seed_recall": 0.0, "linked_recall": pytest.approx(2 / 3),
        "pool_recall": pytest.approx(1 / 3), "pool_chunks": 7}


def test_a_method_without_a_reranker_gets_no_pool_fields():
    assert run_retrieval.pool(Retrieved(["A"], []), [["A"]]) == {}
    # a reranker over fused candidates has a pool but no seeds or links
    fused = Retrieved(["A"], [], trace={"pool": ["A", "B"], "candidates": 2})
    assert run_retrieval.pool(fused, [["B"]]) == {"pool_recall": 1.0, "pool_chunks": 2}


def test_the_rows_of_a_link_expansion_run_carry_the_pool_fields(index, tmp_path,  # noqa: F811
                                                               monkeypatch):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path)
    questions = [{"id": "Q1", "type": "link-following", "subtype": "opaque/x",
                  "question": "Alpha", "evidence": [["Gamma"], ["Beta"]]}]
    row = run_retrieval.run(index, "graph_expand", methods.make_graph_expand(seeds=1),
                            questions, "fake")[0]
    # Gamma is one link from the seed; Beta is linked to nothing
    assert (row["seed_recall"], row["linked_recall"], row["pool_recall"],
            row["pool_chunks"]) == (0.0, 0.5, 0.5, 3)


def _rows(recalls: list[float], pools: list[float] | None, chunks: list[int] | None = None):
    out = []
    for i, value in enumerate(recalls):
        row = {"id": f"Q{i}", "corpus": "toy", "type": "factoid", "subtype": "plain",
               "seconds": 0.001, "context_tokens": 100, "recall@5": value,
               "complete@5": float(value == 1.0), "recall@10": value, "mrr": value,
               "ndcg@10": value, "shown_recall@5": value, "shown_complete@5": 0.0,
               "chunk": [256, 32], "child": [64, 16], "questions_sha": "abc",
               "code": "c0de", "commit": "abc1234"}  # every row carries the code since R1
        if pools is not None:
            row |= {"pool_recall": pools[i], "pool_chunks": (chunks or [30] * len(pools))[i]}
        out.append(row)
    return out


def test_pool_coverage_is_summarised_only_for_the_methods_that_have_a_pool(capsys):
    runs = {("toy", "fake", "dense"): _rows([1.0, 0.0, 0.5, 0.5], None),
            ("toy", "fake", "hybrid_rerank"): _rows([1.0, 0.0, 0.5, 1.0], [1.0, 0.5, 0.5, 1.0],
                                                    [30, 30, 28, 12])}
    table = {r["method"]: r for r in summary.retrieval_table(runs) if r["questions"] == "all"}
    assert (table["hybrid_rerank"]["pool_recall"], table["hybrid_rerank"]["pool_chunks"]) == (
        0.75, 29)
    assert table["hybrid_rerank"]["pool_recall_interval"] == "wilson"
    assert (table["dense"]["pool_recall"], table["dense"]["pool_chunks"]) == (None, None)
    # dense has no pool by design: that is not a file written before the field existed
    assert summary.stale_note(runs) == ""


def test_pool_coverage_is_compared_between_two_methods_that_both_have_a_pool():
    runs = {("toy", "fake", "dense"): _rows([1.0, 0.0, 0.5, 0.5], None),
            ("toy", "fake", "hybrid_rerank"): _rows([1.0, 0.0, 0.5, 1.0], [1.0, 0.5, 0.5, 1.0]),
            ("toy", "fake", "graph_expand"): _rows([1.0, 1.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0])}
    pairs = summary.method_pairs(runs)
    pooled = [(p["method"], p["baseline"], p["diff"]) for p in pairs
              if p["metric"] == "pool_recall" and p["questions"] == "all"]
    assert pooled == [("graph_expand", "hybrid_rerank", 0.25)]


def test_a_pool_field_on_only_some_rows_of_a_file_is_refused():
    rows = _rows([1.0, 0.0], [1.0, 0.5])
    del rows[1]["pool_recall"]
    with pytest.raises(ValueError, match="1 of 2 rows lack pool_recall"):
        summary.retrieval_table({("toy", "fake", "hybrid_rerank"): rows})

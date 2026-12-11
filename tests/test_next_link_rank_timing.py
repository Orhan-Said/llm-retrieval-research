"""The timing tables of link_rank on hand-made latency and stage rows
(lrr.next.link_rank.summary.latency_table and stages_table)."""

import pytest
from next_link_rank_toy import V1

from lrr.next.link_rank import summary

IDS = ["Q1", "Q2"]


def timed(method, round_, latencies):
    return {"corpus": "vault-S", "embedder": "bge-base", "method": method, "round": round_,
            "ids": IDS, "latencies_ms": latencies, "errors": 0, "load1": 2.0, **V1}


def stage(method, round_, qid, rerank, context):
    return {"method": method, "round": round_, "id": qid, "corpus": "vault-S",
            "ms": {"seeds": 1.0, "context": context, "rerank": rerank, "order": 0.1}, **V1}


ROWS = [timed("graph_expand", 1, [100.0, 200.0]), timed("link_context", 1, [150.0, 200.0]),
        timed("link_bonus", 1, [100.0, 100.0]),
        timed("graph_expand", 2, [100.0, 100.0]), timed("link_context", 2, [300.0, 100.0]),
        timed("link_bonus", 2, [100.0, 100.0])]


def test_the_ratio_to_graph_expand_is_a_median_of_per_round_medians():
    found = {r["method"]: r for r in summary.latency_table(ROWS)}
    # Round 1: 150/100 and 200/200, median 1.25. Round 2: 3.0 and 1.0, median 2.0.
    assert (found["link_context"]["ratio_to_graph_expand"], found["link_context"]["ratio_min"],
            found["link_context"]["ratio_max"]) == (1.625, 1.25, 2.0)
    assert found["graph_expand"]["ratio_to_graph_expand"] == 1.0
    assert found["link_context"]["code"] == V1["code"]


def test_stage_shares_and_the_rerank_ratio_to_link_bonus():
    stages = [stage("link_context", 0, "Q1", 999.0, 1.0),  # warm-up, left out
              stage("link_context", 1, "Q1", 75.0, 15.0), stage("link_context", 1, "Q2", 100.0,
                                                                  20.0),
              stage("link_context", 2, "Q1", 150.0, 30.0), stage("link_context", 2, "Q2", 50.0,
                                                                  10.0),
              stage("link_bonus", 1, "Q1", 50.0, 1.0), stage("link_bonus", 1, "Q2", 50.0, 1.0),
              stage("link_bonus", 2, "Q1", 50.0, 1.0), stage("link_bonus", 2, "Q2", 50.0, 1.0),
              {"method": "graph_expand", "round": 1, "id": "Q1", "ms": None,
               "corpus": "vault-S", **V1}]
    quality = {"link_context": [{"id": "Q1", "reranker_tokens": 10},
                                {"id": "Q2", "reranker_tokens": 30},
                                {"id": "Q9", "reranker_tokens": 99}]}
    found = {r["method"]: r for r in summary.stages_table(ROWS, stages, quality)}
    assert set(found) == {"link_context", "link_bonus"}
    mine = found["link_context"]
    # Every link_context round spends half its time reranking and a tenth on context.
    assert (mine["rerank_share"], mine["rerank_share_min"], mine["rerank_share_max"]) == (
        0.5, 0.5, 0.5)
    assert mine["context_share"] == pytest.approx(0.1)
    # Rerank against link_bonus: round 1 1.5 and 2.0 (median 1.75), round 2 3.0 and 1.0.
    assert (mine["rerank_ratio_to_link_bonus"], mine["ratio_min"], mine["ratio_max"]) == (
        1.875, 1.75, 2.0)
    assert mine["reranker_tokens_median"] == 20

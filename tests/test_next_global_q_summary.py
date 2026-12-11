"""The summary tables, from hand-made rows: coverage means, retention counts against the
world model, the costs table, and a complete contrast."""

import pytest
from next_global_q_toy import V1, question

from lrr.next.global_q import summary, summary_nollm


def cov(method: str, scope: str, recall10: float, spread: int) -> dict:
    return {"corpus": "vault-S", "method": method, "scope": scope, "recall@5": recall10 / 2,
            "recall@10": recall10, "complete@5": 0.0, "ceiling@10": 1.0, "scope@10": None,
            "spread_c1": spread}


def test_coverage_means_per_method_and_scope():
    rows = [cov("bm25", "corpus", 0.5, 3), cov("bm25", "corpus", 0.25, 7),
            cov("bm25", "division", 1.0, 1)]
    table = summary_nollm.coverage_table(rows)
    assert [(r["method"], r["scope"], r["n"]) for r in table] == [("bm25", "corpus", 2),
                                                                  ("bm25", "division", 1)]
    assert table[0]["recall@10"] == 0.375
    assert table[0]["recall@5"] == 0.1875
    assert table[0]["scope@10"] is None
    assert table[0]["spread_c1_median"] == 5


def test_retention_counts_the_facts_of_the_member_notes():
    # INC-1003: a certificate pinned to the wrong region, a latency SLO burn alert, SEV3.
    # ADR-0106: event sourcing, it halved the projected hosting bill.
    row = {"level": "C1", "target": 600, "set": 0, "members": ["INC-1003", "ADR-0106"],
           "summary": "INC-1003 (SEV3) came from a certificate pinned to the wrong region. "
                      "ADR-0106 chose event sourcing."}
    table = summary_nollm.retention_table("vault-S", [row, row | {"error": "x"}])
    assert [(r["fact"], r["kept"], r["n"]) for r in table] == [
        ("chosen", 1, 1), ("detection", 0, 1), ("rationale", 0, 1), ("root_cause", 1, 1),
        ("severity", 1, 1)]


def test_the_costs_table_sets_measured_cost_beside_the_quote(tmp_path, monkeypatch):
    from lrr.next import common

    monkeypatch.setattr(common, "RAW_NEXT", tmp_path)
    quotes = [{"kind": "answers", "arm": "gq_rag_ref", "quote_typical_usd": 0.001,
               "quote_bound_usd": 0.02, "prompt_tokens_per_q": 2500},
              {"kind": "build", "arm": "C1_t600"}]
    answers = [{"arm": "gq_rag_ref", "usd": 0.002}, {"arm": "gq_rag_ref", "usd": 0.004},
               {"arm": "gq_rag_ref", "usd": 0.5, "error": "x"}]
    table = summary_nollm.costs_table("vault-S", quotes, answers)
    assert len(table) == 1
    assert table[0]["measured_usd_per_q"] == pytest.approx(0.003)
    assert (table[0]["build_usd"], table[0]["quote_bound_usd"]) == (0.0, 0.02)


def scored(arm: str, qid: str, family: str, primary: float) -> dict:
    return {"arm": arm, "repeat": 0, "id": qid, "family": family, "scope": "corpus",
            "kind": "number", "primary": primary, "usd": 0.001, **V1}


def test_a_complete_contrast_has_a_difference_and_a_holm_column():
    qs = [question("GC01", "q1", ["1"], family="a") | V1,
          question("GC02", "q2", ["2"], family="b") | V1]
    rows = [scored("gq_community_c1_t600", "GC01", "a", 1.0),
            scored("gq_community_c1_t600", "GC02", "b", 1.0),
            scored("gq_rag_ref", "GC01", "a", 0.0), scored("gq_rag_ref", "GC02", "b", 1.0)]
    out = summary.contrasts_table("vault-L", rows, qs, 1)
    first = out[0]
    assert (first["hypothesis"], first["complete"], first["diff"]) == ("H1a", True, 0.5)
    assert (first["ahead"], first["behind"], first["families"]) == (1, 0, 2)
    # Holm runs over all six contrasts; the five incomplete ones count as p = 1.
    assert first["p_holm"] == pytest.approx(min(1.0, 6 * first["p"]))
    assert all("p_holm" not in row for row in out[1:])
    assert all(not row["complete"] for row in out[1:])
    table = summary.answers_table("vault-L", rows, qs, 1)
    community = next(r for r in table if r["arm"] == "gq_community_c1_t600"
                     and r["scope"] == "corpus")
    assert (community["primary"], community["n"], community["complete"]) == (1.0, 2, True)

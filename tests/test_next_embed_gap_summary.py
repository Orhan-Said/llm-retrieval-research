"""Summary tables of embed_gap from hand-made raw rows."""

import pytest

from lrr.next import common
from lrr.next.embed_gap import summary, summary_probe

V = {"code": "k1", "commit": "c0ffee1"}


def ret(cell, method, qid, recall, kind="factoid"):
    return {"corpus": "vault-XL", "cell": cell, "method": method, "id": qid, "type": kind,
            "subtype": "x", "recall@5": recall, "ndcg@10": recall, "mrr": recall,
            "shown_recall@5": recall, "context_tokens": 100, "query_variant": cell[:2],
            "passage_variant": cell[3:5], "arm": "vec", **V}


def test_lead_pairs_is_a_difference_in_differences():
    rows = [ret("Q0-P0", "graph_expand", "Q1", 1.0), ret("Q0-P0", "graph_expand", "Q2", 0.5),
            ret("Q0-P0", "hybrid_rerank", "Q1", 0.5), ret("Q0-P0", "hybrid_rerank", "Q2", 0.5),
            ret("QI-P0", "graph_expand", "Q1", 0.5), ret("QI-P0", "graph_expand", "Q2", 0.5),
            ret("QI-P0", "hybrid_rerank", "Q1", 0.5), ret("QI-P0", "hybrid_rerank", "Q2", 0.5)]
    found = [r for r in summary.lead_pairs(rows) if r["group"] == "all"]
    assert [(r["cell"], r["did"], r["differing"]) for r in found] == [
        ("Q0-P0", 0.25, 1), ("QI-P0", 0.0, 0)]
    assert found[0]["lead"] == 0.25 and found[0]["size"] == "XL"
    assert found[0]["changes_model"] is False


def test_lead_pairs_mark_the_cell_that_changes_the_model():
    rows = [ret(cell, method, "Q1", 0.5) for cell in ("E-QP", "QI-P0")
            for method in ("graph_expand", "hybrid_rerank")]
    found = {r["cell"]: r["changes_model"] for r in summary.lead_pairs(rows)}
    assert found == {"E-QP": True, "QI-P0": False}


def test_retrieval_pairs_compare_each_cell_with_today():
    rows = [ret("QI-P0", "dense", "Q1", 0.0), ret("QI-P0", "dense", "Q2", 0.0),
            ret("Q0-P0", "dense", "Q1", 1.0), ret("Q0-P0", "dense", "Q2", 0.0)]
    pairs = summary.retrieval_pairs(rows)
    recall = [p for p in pairs if p["metric"] == "recall@5" and p["group"] == "all"]
    assert len(recall) == 1
    got = recall[0]
    assert (got["cell"], got["baseline"], got["diff"], got["ahead"], got["behind"]) == (
        "Q0-P0", "QI-P0", 0.5, 1, 0)
    assert got["family"] == "primary" and got["changes_model"] is False


def test_an_untestable_member_counts_as_p_one_in_its_family():
    rows = [{"family": "mechanism", "p": 0.01}, {"family": "mechanism", "p": 0.02},
            {"family": "mechanism", "p": None, "testable": False}]
    adjusted = summary.adjust_families(rows, {"mechanism": 3})
    assert [r["p_holm"] for r in adjusted] == pytest.approx([0.03, 0.04, None])


def test_diagnostic_rows_pair_with_dense_today_and_carry_no_method():
    search = "exact dense search with the shifted question vector"
    shifted = [{**ret("QS-P0", None, q, v), "search": search} for q, v in (("Q1", 1.0),
                                                                           ("Q2", 1.0))]
    today = [ret("QI-P0", "dense", "Q1", 0.0), ret("QI-P0", "dense", "Q2", 1.0),
             ret("QI-P0", "hybrid_rerank", "Q1", 0.0), ret("QI-P0", "hybrid_rerank", "Q2", 0.0)]
    pairs = summary.diagnostic_pairs(shifted, today)
    got = [p for p in pairs if p["metric"] == "recall@5" and p["group"] == "all"]
    assert [(p["cell"], p["baseline"], p["baseline_method"], p["diff"], p["search"])
            for p in got] == [("QS-P0", "QI-P0", "dense", 0.5, search)]
    assert all("method" not in p for p in pairs)
    table = summary.diagnostic_table(shifted)
    assert {(r["cell"], r["n"], r["search"]) for r in table if r["group"] == "all"} == {
        ("QS-P0", 2, search)}
    assert all("method" not in r for r in table)


def test_holm_through_common():
    assert common.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_families_get_holm_adjusted_p():
    rows = [{"family": "primary", "p": 0.01}, {"family": "primary", "p": 0.04},
            {"family": "mechanism", "p": 0.02}, {"family": "exploratory", "p": 0.001}]
    adjusted = summary.adjust_families(rows)
    assert [r["p_holm"] for r in adjusted] == pytest.approx([0.02, 0.04, 0.02, None])
    assert "p_holm" not in rows[0]


def probe_row(build, per_query, query="held-out"):
    return {"corpus": "vault-XL", "store": "pgvector-hnsw", "variant": "ef40",
            "passage_variant": "P0", "queries": query, "query_variant": None, "perturb": None,
            "build": build,
            "size": "XL", "recall@10": sum(per_query) / len(per_query), "per_query": per_query,
            "queries_with_full_recall": sum(v == 1.0 for v in per_query),
            "n": len(per_query), "errors": 0, "segments": None, "plan": ["Index Scan"], **V}


def test_probe_table_gives_the_mean_and_range_of_builds():
    rows = [probe_row(0, [0.6, 0.6]), probe_row(1, [0.7, 0.7]), probe_row(2, [0.65, 0.65])]
    table = summary_probe.probe_table(rows, {})
    whole = [r for r in table if r["twin"] == "all"]
    assert len(whole) == 1
    got = whole[0]
    assert got["recall@10"] == pytest.approx(0.65)
    assert (got["recall@10_min"], got["recall@10_max"]) == (0.6, 0.7)
    assert (got["builds"], got["n"], got["plan_is_index"]) == (3, 2, True)


def test_twin_strata_split_the_queries_by_their_geometry():
    rows = [probe_row(0, [1.0, 0.5]), probe_row(1, [1.0, 0.7])]
    twins = {("vault-XL", "P0", "held-out"): [True, False]}
    table = {r["twin"]: r for r in summary_probe.probe_table(rows, twins)}
    assert table["yes"]["recall@10"] == pytest.approx(1.0)
    assert table["no"]["recall@10"] == pytest.approx(0.6)
    assert (table["no"]["recall@10_min"], table["no"]["recall@10_max"]) == (0.5, 0.7)


def test_tables_refuse_two_code_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "SUMMARY", tmp_path)
    with pytest.raises(ValueError, match="more than one code version"):
        common.write_table("embed_gap", "probe", [{"x": 1, **V},
                                                  {"x": 2, "code": "k2", "commit": "c2"}])

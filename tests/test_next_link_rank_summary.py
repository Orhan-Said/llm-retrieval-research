"""The link_rank summary tables on hand-made rows (lrr.next.link_rank.tables)."""

import pytest
from next_link_rank_toy import V1, V2, row

from lrr.next import common
from lrr.next.link_rank import decide, summary, tables


def method_rows(recall, version=V1, kind="factoid", subtype="office"):
    return [row(f"Q{i}", kind, subtype, version, **{"recall@5": r, "complete@5": r,
                                                     "mrr": r})
            for i, r in enumerate(recall)]


def find(pairs, **match):
    hits = [p for p in pairs if all(p[k] == v for k, v in match.items())]
    assert len(hits) == 1, hits
    return hits[0]


def test_a_pair_row_counts_questions_ahead_and_behind():
    runs = {"vault-S": {"link_context": method_rows([1.0, 0.5, 0.0]),
                        "graph_expand": method_rows([0.5, 0.5, 0.5])}}
    pairs = tables.pairs_table(runs)
    found = find(pairs, method="link_context", baseline="graph_expand", questions="all",
                 metric="recall@5")
    assert (found["n"], found["diff"], found["differing"], found["ahead"],
            found["behind"]) == (3, 0.0, 2, 1, 1)
    assert found["sign_p"] == 1.0
    assert found["role"] == "descriptive"
    assert find(pairs, questions="not-alias", metric="recall@5")["role"] == "primary"
    assert find(pairs, questions="not-alias", metric="complete@5")["role"] == "guard"
    assert find(pairs, questions="factoid", metric="recall@5")["role"] == "guard"
    assert find(pairs, questions="factoid", metric="mrr")["role"] == "descriptive"
    assert {p["code"] for p in pairs} == {V1["code"]}


def test_a_table_refuses_rows_of_two_codes():
    runs = {"vault-S": {"link_context": method_rows([1.0, 0.5, 0.0]),
                        "graph_expand": method_rows([0.5, 0.5, 0.5], version=V2)}}
    with pytest.raises(ValueError, match="more than one code"):
        tables.pairs_table(runs)


def alias_pair(corpus, method, ahead, baseline="graph_expand"):
    return {"corpus": corpus, "embedder": "bge-base", "method": method,
            "baseline": baseline, "questions": "link-following/alias", "metric": "recall@5",
            "role": "primary", "n": 13, "low": 0.1, "high": 0.4, "diff": 0.2,
            "ahead": ahead, "behind": 0, "differing": ahead,
            "sign_p": 2 * 0.5 ** ahead, **V1}


def test_alias_must_be_raised_on_every_size():
    pairs = [alias_pair("vault-S", "link_context", 6), alias_pair("vault-L", "link_context", 6),
             alias_pair("vault-XL", "link_context", 5),
             *(alias_pair(c, "link_bonus", 7) for c in ("vault-S", "vault-L", "vault-XL"))]
    found = tables.decisions_table(pairs, {}, reps=1)
    by = {(r["corpus"], r["method"]): r for r in found}
    assert [by[(c, "link_context")]["outcome"] for c in ("vault-S", "vault-L", "vault-XL")] == [
        "raised", "raised", "not raised"]
    assert {r["raised_all_sizes"] for r in found if r["method"] == "link_context"} == {False}
    assert {r["raised_all_sizes"] for r in found if r["method"] == "link_bonus"} == {True}
    # Holm over the six alias tests: the smallest p (2 / 128) times six.
    assert by[("vault-S", "link_bonus")]["sign_p_holm"] == pytest.approx(6 * 2 / 128)
    assert by[("vault-S", "link_bonus")]["holm_family"] == 6


def test_the_guard_class_and_null_churn_of_a_not_alias_row():
    a = method_rows([1.0, 0.0, 0.5, 0.5])
    b = method_rows([0.0, 1.0, 0.5, 0.5])
    pairs = tables.pairs_table({"vault-S": {"link_bonus": a, "graph_expand": b}})
    found = tables.decisions_table(pairs, {"vault-S": {"link_bonus": a, "graph_expand": b}},
                                   reps=5)
    assert [(r["rule"], r["outcome"]) for r in found] == [("not_alias", "inconclusive")]
    # The simulation gets the row's own churn: two differences of size 1 in four.
    assert found[0]["null_inconclusive"] == decide.null_inconclusive(
        [1.0, 1.0], 4, -0.06, 5, 20261209)
    assert found[0]["differing"] == 2
    assert found[0]["null_reps"] == 5


def test_answer_ranks_against_graph_expand():
    def alias(ranks):
        return [row(f"L{i}", "link-following", "alias/x", V1, answer_rank=r,
                    evidence=[["J"], ["X"]]) for i, r in enumerate(ranks)]
    runs = {"vault-S": {"graph_expand": alias([7, 2, None, 3]),
                        "link_context": alias([3, 6, 4, 3])}}
    found = find(tables.answer_rank_table(runs), method="link_context")
    assert (found["n"], found["answer_in_pool"], found["answer_top5"],
            found["answer_rank_median"]) == (4, 4, 3, 3.5)
    assert (found["into_top5"], found["out_of_top5"], found["better"], found["worse"],
            found["same"]) == (2, 1, 2, 1, 1)


def test_the_checks_table_reads_every_corpus_and_orders_its_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    check = {"check": "beta0", "corpus": "vault-S", "method": "link_bonus", "n": 2,
             "passed": 1, "differing": "Q2", "value": None, "extra": 1, **V1}
    common.write_rows("link_rank", "checks__vault-S", [check])
    common.write_rows("link_rank", "checks_latency__vault-S", [{**check, "check": "x"}])
    found = summary.checks_table()
    assert [r["check"] for r in found] == ["beta0", "x"]
    assert list(found[0]) == ["check", "corpus", "method", "n", "passed", "differing_ids",
                              "value", "published_code", "published_commit", "extra", "code",
                              "commit"]
    assert found[0]["differing_ids"] == "Q2"

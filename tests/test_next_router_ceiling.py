"""The evidence-level ceiling of routing (H2) and the check that re-run retrieval
gives the published per-question scores."""

import pytest

from lrr.next.router import ceiling

V = {"code": "aaaa111111", "commit": "abc1234"}


def test_reach_takes_the_gold_answer_only_on_the_structured_path():
    assert ceiling.reach("sql", 1.0, 0.0) == 1.0
    assert ceiling.reach("sql", None, 0.0) == 0.0
    assert ceiling.reach("text", 1.0, 0.0) == 0.0
    assert ceiling.oracle_reach(1.0, 0.0) == 1.0
    assert ceiling.oracle_reach(None, 1.0) == 1.0
    assert ceiling.oracle_reach(None, 0.0) == 0.0


def _ceiling(router, reaches, groups):
    return [{"size": "S", "method": "graph_expand", "router": router, "setting": "x",
             "id": f"Q{i}", "reach": reach, "evidence_groups": g, **V}
            for i, (reach, g) in enumerate(zip(reaches, groups, strict=True))]


def test_ceiling_pairs_count_how_many_gains_lie_past_five_contexts():
    groups = [6, 1, 2, 1]
    rows = _ceiling("classifier", [1, 1, 0, 1], groups) + _ceiling("always_text",
                                                                   [0, 1, 0, 1], groups)
    (pair,) = ceiling.ceiling_pairs(rows)
    assert pair["router"] == "classifier"
    assert pair["against"] == "always_text"
    assert pair["diff"] == 0.25
    assert pair["differing"] == 1
    assert pair["over_five"] == 1
    assert pair["n"] == 4


def test_the_ceiling_table_has_one_line_per_router():
    rows = _ceiling("classifier", [1, 1, 0, 1], [1, 1, 1, 1])
    (line,) = ceiling.ceiling_table(rows)
    assert line["reach"] == 0.75
    assert line["n"] == 4
    assert line["reach_low"] == pytest.approx(0.3006, abs=1e-4)


def _published(recall_f001=1.0):
    return [{"id": "F001", "docs": ["a"], "recall@5": recall_f001, "complete@5": 1.0,
             "mrr": 1.0, "ndcg@10": 1.0, "shown_recall@5": 1.0, "shown_complete@5": 1.0, **V},
            {"id": "F002", "docs": ["b"], "recall@5": 0.5, "complete@5": 0.0, "mrr": 0.5,
             "ndcg@10": 0.5, "shown_recall@5": 0.5, "shown_complete@5": 0.0, **V}]


def test_reproduction_names_the_questions_and_fields_that_differ():
    same = ceiling.reproduction("vault-S", "graph_expand", _published(), _published())
    assert same["reproduces"] is True
    assert same["differing"] == ""
    assert same["fields_differing"] == []
    assert same["published_code"] == "aaaa111111"
    changed = ceiling.reproduction("vault-S", "graph_expand", _published(), _published(0.5))
    assert changed["reproduces"] is False
    assert changed["differing"] == "F001"
    assert changed["fields_differing"] == ["recall@5"]
    assert changed["corpus"] == "vault-S"


def test_ceiling_rows_route_each_answerable_question():
    retrieval = [{"id": "X009", "type": "cross-note", "shown_complete@5": 0.0},
                 {"id": "F003", "type": "factoid", "shown_complete@5": 1.0}]
    gold_em = {"X009": 1.0}
    groups = {"X009": 6, "F003": 1}
    routes = {("classifier", "c"): {"X009": True, "F003": True},
              ("always_text", "none"): {"X009": False, "F003": False}}
    rows = ceiling.ceiling_rows("S", "graph_expand", retrieval, gold_em, groups, routes)
    reach = {(r["router"], r["id"]): r["reach"] for r in rows}
    assert reach == {("classifier", "X009"): 1.0, ("classifier", "F003"): 1.0,
                     ("always_text", "X009"): 0.0, ("always_text", "F003"): 1.0,
                     ("oracle", "X009"): 1.0, ("oracle", "F003"): 1.0}
    x009 = next(r for r in rows if r["router"] == "classifier" and r["id"] == "X009")
    assert x009["route"] == "sql"
    assert x009["gold_em"] == 1.0
    assert x009["evidence_groups"] == 6

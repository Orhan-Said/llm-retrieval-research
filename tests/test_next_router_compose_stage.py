"""The compose stage of the router follow-up on made-up main-run rows: which composed
line is the one primary comparison, which text arms are composed, the refusals of
stored routes from other code and of arms with unequal repeats, and the measured cost
of the LLM router's first call."""

import pytest
from next_router_toy import QUESTIONS, SQL, TEXT, complete_files, generation, good

from lrr.next import common
from lrr.next.router import compose, composed_tables, stage_compose

V = {"code": "aaaa111111", "commit": "abc1234"}
ROUTES = {("classifier", "lambda=1.0;threshold=0.5;seeds=5"): {"A": False, "B": True},
          ("keyword", "K_FULL"): {"A": True, "B": True}}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    return tmp_path


def _made(arm=TEXT, chosen=False):
    loaded = generation(complete_files(arms=(SQL, arm)))
    sql, text = compose.inputs(loaded, arm, QUESTIONS)
    return stage_compose.composed_rows(sql, text, arm, chosen, ROUTES, QUESTIONS, dict(V))


def test_exactly_one_composed_pair_is_primary():
    rows = _made()
    pairs = composed_tables.composed_pairs(rows, QUESTIONS)
    primary = [(p["router"], p["fallback_rule"], p["questions"], p["metric"])
               for p in pairs if p["primary"]]
    assert primary == [("classifier", "trace", "all", "em")]
    assert all(p["exploratory"] is not p["primary"] for p in pairs)


def test_a_text_arm_chosen_after_the_run_is_never_primary_and_says_so():
    rows = _made("hybrid_rerank", chosen=True)
    pairs = composed_tables.composed_pairs(rows, QUESTIONS)
    assert [p for p in pairs if p["primary"]] == []
    assert {p["chosen_after_run"] for p in pairs} == {True}
    lines = composed_tables.composed_table(rows, QUESTIONS)
    assert {r["chosen_after_run"] for r in lines} == {True}
    costs = composed_tables.wrong_route_costs(rows, {"A": True, "B": False})
    assert costs
    assert {r["chosen_after_run"] for r in costs} == {True}
    assert {p["chosen_after_run"] for p in composed_tables.composed_pairs(_made(), QUESTIONS)} \
        == {False}


def test_composed_rows_hold_every_router_both_rules_and_the_oracle():
    rows = _made()
    count = {}
    for r in rows:
        count[(r["router"], r["fallback_rule"])] = count.get((r["router"], r["fallback_rule"]),
                                                             0) + 1
    # 3 repeats x 2 questions per router and rule; the oracle is one row per question
    assert count[("classifier", "trace")] == 6
    assert count[("keyword", "trace+not_found")] == 6
    assert count[("sql_only", "trace")] == 6
    assert count[("oracle", "trace")] == 2
    assert {r["fallback"] for r in rows if r["router"] == "sql_only"} == {False}
    assert {r["route"] for r in rows if r["router"] == "sql_first"} == {"sql"}
    assert {r["route"] for r in rows if r["router"] == "always_text"} == {"text"}


def test_stored_routes_from_other_code_are_refused(results):
    common.write_rows("router", "routes", [
        {"corpus": "vault", "primary": True, "router": "classifier", "setting": "s",
         "id": "A", "routed_sql": True, "code": "bbbb222222", "commit": "abc1234"}])
    with pytest.raises(stage_compose.Refused, match="rerun the llm-free stage"):
        stage_compose.stored_routes("aaaa111111")
    assert stage_compose.stored_routes("bbbb222222") == {("classifier", "s"): {"A": True}}


def test_the_best_text_arm_is_chosen_among_complete_arms_only():
    files = complete_files(arms=(SQL, TEXT), em=0.5)
    # hybrid_rerank scores 1.0 on what it has, but lacks B in repeat 2
    files |= complete_files(skip=("hybrid_rerank", 2, "B"), arms=("hybrid_rerank",))
    loaded = generation(files)
    assert compose.best_text_arm(loaded, QUESTIONS) == TEXT
    assert stage_compose.text_arms(loaded, QUESTIONS) == [(TEXT, False),
                                                          ("hybrid_rerank", False)]
    files |= complete_files(arms=("bm25",), em=0.75)
    loaded = generation(files)
    assert compose.best_text_arm(loaded, QUESTIONS) == "bm25"
    assert stage_compose.text_arms(loaded, QUESTIONS)[-1] == ("bm25", True)


def test_arms_with_different_repeats_are_refused():
    files = complete_files()
    files[("vault-S", SQL, 3)] = [good(SQL, 3, q, 1.0, 0.001, rows=1) for q in ("A", "B")]
    with pytest.raises(ValueError, match="repeats"):
        compose.inputs(generation(files), TEXT, QUESTIONS)
    sql = compose.slots(files, "vault-S", SQL)
    text = compose.slots(files, "vault-S", TEXT)
    with pytest.raises(ValueError, match="repeats"):
        compose.compose(sql, text, {"A": False}, "trace", TEXT)


def _sql_row(repeat, qid, calls):
    return {"corpus": "vault-S", "arm": SQL, "repeat": repeat, "id": qid, **V, "em": 1.0,
            "calls": [{"purpose": p, "usd": usd} for p, usd in calls]}


def test_the_llm_routers_cost_is_the_mean_of_text2sqls_first_call():
    files = {("vault-S", SQL, 0): [_sql_row(0, "A", [("sql", 0.0002), ("answer", 0.001)]),
                                   _sql_row(0, "B", [("sql", 0.0004)])],
             ("vault-S", TEXT, 0): [good(TEXT, 0, "A", 1.0, 0.003)]}
    cost = compose.first_call_cost(generation(files))
    assert cost == {"corpus": "vault-S", "arm": SQL, "first_calls": 2,
                    "first_call_usd_mean": 0.0003}
    routing = [{"corpus": "musique", "router": router, "setting": setting, "primary": primary,
                "target": "sql_friendly", "n": 150, "routed_sql": sent, **V}
               for router, setting, primary, sent in (
                   ("classifier", "c", True, 94), ("classifier", "d", False, 3),
                   ("keyword", "K_FULL", True, 31))]
    lines = composed_tables.llm_router_cost({**V, **cost}, routing)
    assert [(r["router"], r["musique_routed_sql"]) for r in lines] == [("classifier", 94),
                                                                         ("keyword", 31)]
    assert lines[0]["musique_fp_usd"] == pytest.approx(0.0282)
    assert lines[1]["musique_fp_usd"] == pytest.approx(0.0093)
    assert lines[0]["first_call_usd_mean"] == 0.0003
    assert lines[0]["code"] == "aaaa111111"

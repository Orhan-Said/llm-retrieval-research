"""The stages around the router's measurements: the sweep settings, the compose stage
before and after the paid run, the oracle bound and the cost of wrong routes, and the
summary tables built from raw rows."""

import numpy as np
import pytest

from lrr.next import common
from lrr.next.router import classifier, composed_tables, stage_compose, stage_free, summary
from lrr.summary_generation import Generation

V = {"code": "aaaa111111", "commit": "abc1234"}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    return tmp_path


def _model(seeds=(1, 2, 3, 4, 5)):
    questions = [{"seed": s, "question": f"q{s}{i}", "sql_friendly": bool(i)}
                 for s in seeds for i in range(2)]
    x = np.array([[1.0 if q["sql_friendly"] else -1.0, 0.1 * q["seed"]] for q in questions])
    y = np.array([int(q["sql_friendly"]) for q in questions])
    return {"seeds": list(seeds), "questions": questions, "x": x, "y": y, "lambda": 1.0}


def test_the_sweep_has_45_classifier_settings_and_one_primary():
    tests = {"vault": np.array([[1.0, 0.0], [-1.0, 0.0]]), "musique": np.array([[-1.0, 0.0]])}
    routes = stage_free.classifier_routes(_model(), tests, classifier.SWEEP_SEEDS)
    settings = {setting for setting, *_ in routes}
    assert len(settings) == 45
    primary = {(setting, corpus) for setting, is_primary, corpus, *_ in routes if is_primary}
    assert primary == {("lambda=1.0;threshold=0.5;seeds=5", "vault"),
                       ("lambda=1.0;threshold=0.5;seeds=5", "musique")}
    vault = next(r for r in routes if r[0] == "lambda=1.0;threshold=0.5;seeds=5"
                 and r[2] == "vault")
    assert vault[3] == [True, False]


def test_primary_routes_add_always_text():
    rows = [{"corpus": "vault", "primary": True, "router": "keyword", "setting": "K_FULL",
             "id": "A", "routed_sql": True},
            {"corpus": "vault", "primary": False, "router": "keyword", "setting": "K_COUNT",
             "id": "A", "routed_sql": False},
            {"corpus": "musique", "primary": True, "router": "keyword", "setting": "K_FULL",
             "id": "M", "routed_sql": True}]
    assert stage_free.primary_routes(rows) == {("keyword", "K_FULL"): {"A": True},
                                               ("always_text", "none"): {"A": False}}


def test_compose_before_the_paid_run_says_so_and_writes_nothing(results, monkeypatch, capsys):
    monkeypatch.setattr(stage_compose, "load_generation",
                        lambda: Generation({}, {}, {}, {}))
    assert stage_compose.run_compose() == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    assert "no generation rows yet" in out[0]
    assert not (results / "raw").exists()
    assert not (results / "summary").exists()


def test_compose_refuses_when_the_primary_arm_is_incomplete(results, monkeypatch, capsys):
    row = {"corpus": "vault-S", "arm": "text2sql", "repeat": 0, "id": "F001", "em": 1.0,
           **V}
    loaded = Generation({("vault-S", "text2sql"): {0: {"F001": row}}},
                        {("vault-S", "text2sql", 0): [row]}, {("vault-S", "text2sql"): {}}, {})
    monkeypatch.setattr(stage_compose, "load_generation", lambda: loaded)
    monkeypatch.setattr(stage_compose, "run_base", lambda **_: dict(V))
    common.write_rows("router", "routes", [{"corpus": "vault", "primary": True,
                                            "router": "classifier", "setting": "s",
                                            "id": "F001", "routed_sql": True, **V}])
    assert stage_compose.run_compose() == 2
    assert "is not complete" in capsys.readouterr().out
    assert common.read_rows("router", "composed") == []


def _composed(router, scores, routes, usd, fallback=False):
    return [{"corpus": "vault-S", "router": router, "setting": "s", "text_arm": "graph_expand",
             "fallback_rule": "trace", "repeat": 0, "id": qid, "route": route,
             "fallback": fallback and route == "sql", "scored": True,
             "interrupted_only": False, "em": em, "f1": em, "usd": usd, "llm_calls": 1, **V}
            for qid, em, route in zip(("A", "B"), scores, routes, strict=True)]


def test_the_oracle_bound_holds_and_a_breach_stops_the_summary():
    rows = (_composed("always_text", [1.0, 0.0], ["text", "text"], 0.002)
            + _composed("sql_first", [0.0, 1.0], ["sql", "sql"], 0.003)
            + _composed("oracle", [1.0, 1.0], ["best", "best"], 0.0)
            + _composed("classifier", [1.0, 1.0], ["text", "sql"], 0.0025))
    assert composed_tables.oracle_bounds(rows) is True
    broken = [r for r in rows if r["router"] != "oracle"] + _composed(
        "oracle", [1.0, 0.0], ["best", "best"], 0.0)
    with pytest.raises(ValueError, match="beats the oracle"):
        composed_tables.oracle_bounds(broken)


def test_wrong_routes_cost_against_the_text_arm():
    rows = (_composed("always_text", [1.0, 0.0], ["text", "text"], 0.002)
            + _composed("sql_first", [0.0, 1.0], ["sql", "sql"], 0.003, fallback=True)
            + _composed("keyword", [0.0, 0.0], ["sql", "text"], 0.003, fallback=True))
    lines = composed_tables.wrong_route_costs(rows, {"A": False, "B": True})
    keyword = {r["direction"]: r for r in lines if r["router"] == "keyword"}
    # A: sent to SQL though no gold query answers it; it fell back and lost 1.0
    assert keyword["false_positive"]["n"] == 1
    assert keyword["false_positive"]["em_diff"] == -1.0
    assert keyword["false_positive"]["fell_back"] == 1.0
    assert keyword["false_positive"]["extra_usd_mean"] == pytest.approx(0.001)
    # B: kept on text though SQL answers it; SQL would have gained 1.0
    assert keyword["false_negative"]["n"] == 1
    assert keyword["false_negative"]["em_diff"] == 1.0
    assert keyword["false_negative"]["extra_usd_mean"] is None


def test_summary_tables_from_raw_rows(results):
    common.write_rows("router", "training", [{
        "seeds": [1, 2], "kept": 10, "dropped_test": 3, "dropped_dup": 1, "positives": 4,
        "ghost_template_false_kept": 0, "lambda_chosen": 1.0, **V,
        "cv": [{"lambda": 0.1, "f1_mean": 0.5, "f1_per_fold": [0.5, 0.5]},
               {"lambda": 1.0, "f1_mean": 0.75, "f1_per_fold": [0.5, 1.0]}]}])
    common.write_rows("router", "gold", [
        {"size": "S", "id": i, "sql_friendly": label, "em": 1.0, "seconds": s, "build_s": 0.2,
         **V} for i, label, s in (("X001", True, 0.001), ("X013", False, 0.003))])
    assert summary.main() == 0
    training = (results / "summary" / "next_router__training.csv").read_text().splitlines()
    assert training[0].startswith("seeds,kept,dropped_test,dropped_dup,positives,")
    assert training[2].startswith("2,10,3,1,4,0,1.0,0.75,0.5000 1.0000,True,")
    gold = (results / "summary" / "next_router__gold.csv").read_text().splitlines()
    assert gold[1].startswith("S,gold_reachable,2,1.0,")
    assert ",2.0,0.2," in gold[1]  # median of 1 ms and 3 ms
    assert gold[2].startswith("S,sql_friendly,1,1.0,")
    assert not (results / "summary" / "next_router__composed.csv").exists()


def test_the_summary_refuses_llm_free_files_from_two_code_versions(results):
    # a re-run that stopped after the routes leaves the last run's ceiling behind
    common.write_rows("router", "routes", [{"corpus": "vault", "id": "A", **V}])
    common.write_rows("router", "ceiling", [{"size": "S", "id": "A", "code": "bbbb222222",
                                             "commit": "def5678"}])
    with pytest.raises(ValueError, match="llm-free stage") as found:
        summary.main()
    assert "ceiling=bbbb222222" in str(found.value)
    assert "routes=aaaa111111" in str(found.value)
    assert not (results / "summary").exists()


def test_the_summary_refuses_composed_rows_from_other_code_than_the_routes(results):
    common.write_rows("router", "composed", [{"router": "always_text", "code": "bbbb222222",
                                              "commit": "def5678"}])
    common.write_rows("router", "routes", [{"corpus": "vault", "id": "A", **V}])
    with pytest.raises(ValueError, match="compose stage"):
        summary.one_code_per_stage()

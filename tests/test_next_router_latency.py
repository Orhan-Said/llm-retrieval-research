"""Timing the router, the gold structured path and the text path: interleaved rounds,
the check that timed calls gave the right results, and the query plans."""

import sqlite3

from lrr.next.router import latency, summary

V = {"code": "aaaa111111", "commit": "abc1234"}


def _timed(method, corpus, p50s, wrong):
    return [{"corpus": corpus, "embedder": "bge-base", "method": method, "round": i + 1,
             "latencies_ms": [ms], "errors": 0, "failures": {}, "wrong": bad,
             "load1": 15.0 + i, "device": "mps", **V}
            for i, (ms, bad) in enumerate(zip(p50s, wrong, strict=True))]


def test_the_latency_table_reads_the_follow_ups_own_rows():
    rows = (_timed("classifier_dot", "vault", [0.2, 0.2], [0, 0])
            + _timed("classifier_full", "vault", [20.0, 20.0], [0, 0])
            + [{**r, "plan": {"lookup": "search: SEARCH x"}, "vault_notes": 180}
               for r in _timed("gold_sql_S", "vault-S", [1.0, 3.0], [1, 2])]
            + _timed("graph_expand_S", "vault-S", [600.0, 640.0], [None, None])
            + [{"corpus": "vault-S", "method": "build_db_S", "build_s": [0.005, 0.007], **V}])
    lines = {r["variant"]: r for r in summary.latency_table(rows)}
    assert sorted(lines) == ["classifier_dot", "classifier_full", "gold_sql_S",
                             "graph_expand_S"]
    assert lines["classifier_dot"]["embed_share"] == 0.99
    assert lines["classifier_full"]["embed_share"] == 0.99
    assert lines["gold_sql_S"]["embed_share"] is None
    gold = lines["gold_sql_S"]
    assert gold["build_ms_median"] == 6.0
    assert gold["build_ms_min"] == 5.0
    assert gold["build_ms_max"] == 7.0
    assert gold["wrong"] == 3
    assert gold["p50_ms"] == 2.0
    assert gold["rounds"] == 2
    assert gold["plan"] == "lookup: search: SEARCH x"
    assert gold["vault_notes"] == 180
    assert lines["classifier_dot"]["build_ms_median"] is None
    # graph_expand's results are not checked, so its wrong cell stays empty
    assert lines["graph_expand_S"]["wrong"] is None
    assert lines["graph_expand_S"]["p50_ms"] == 620.0


def test_each_variant_is_named_with_the_vault_it_ran_on():
    assert latency.corpus_of("gold_sql_XL_indexed") == "vault-XL"
    assert latency.corpus_of("gold_sql_S") == "vault-S"
    assert latency.corpus_of("graph_expand_XL") == "vault-XL"
    assert latency.corpus_of("classifier_full") == "vault"
    assert latency.corpus_of("keyword") == "vault"


def test_check_results_counts_answers_that_differ_from_the_reference():
    assert latency.check_results({"gold_sql_S": ["3", "5"]}, {"gold_sql_S": ["3", "4"]}) == {
        "gold_sql_S": 1}
    # a variant with no untimed reference was not checked: None, not 0
    assert latency.check_results({"graph_expand_S": [["a"]]}, {}) == {"graph_expand_S": None}


def test_plan_kind_tells_a_scan_from_an_index_search():
    assert latency.plan_kind("SCAN incident") == "scan"
    assert latency.plan_kind(
        "SEARCH incident USING INDEX ix_incident_component (component=?)") == "search"
    assert latency.plan_kind("SEARCH p USING COVERING INDEX ix_person_team (team=?)") == "search"


def test_time_round_runs_every_variant_on_every_question_in_rotation():
    order = []
    ticks = iter(range(100))

    def make(name):
        def call(q):
            order.append((name, q["id"]))
            return name + q["id"]
        return call

    callables = {"a": make("a"), "b": make("b")}
    questions = [{"id": "1"}, {"id": "2"}]
    latencies, results = latency.time_round(callables, questions, 0,
                                            lambda: float(next(ticks)) / 1000)
    assert order == [("a", "1"), ("b", "1"), ("b", "2"), ("a", "2")]
    assert latencies == {"a": [1.0, 1.0], "b": [1.0, 1.0]}
    assert results == {"a": ["a1", "a2"], "b": ["b1", "b2"]}


def test_the_index_statements_make_the_gold_lookups_searches():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE incident (title, date, severity, component)")
    db.execute("CREATE TABLE component (title, owner_team, language, tier)")
    db.execute("CREATE TABLE links (source, target)")
    for table in ("person", "project", "decision", "meeting", "team", "office", "vendor",
                  "handbook", "log", "review", "division"):
        db.execute(f'CREATE TABLE "{table}" (title, team, lead, project, start, joined, date)')
    for statement in latency.index_statements(db):
        db.execute(statement)
    detail = db.execute("EXPLAIN QUERY PLAN SELECT title FROM incident "
                        "WHERE component = 'x'").fetchall()[0][3]
    assert latency.plan_kind(detail) == "search"

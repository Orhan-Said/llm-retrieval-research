"""The router follow-up's LLM-free routing: the frozen keyword patterns, the three
targets, the confusion counts with harmless false positives, and the H1 rule."""

import pytest

from lrr.next.router.routing import (
    K_COUNT,
    K_FULL,
    K_ORDER,
    confusion,
    h1_outcome,
    keyword_route,
    router_pairs,
    routing_table,
    targets,
)

V = {"code": "aaaa111111", "commit": "abc1234"}


def test_the_keyword_patterns_match_counting_and_ordering_words_only():
    assert keyword_route("How many incidents affected components owned by Team X?", K_FULL)
    assert not keyword_route("Who leads Project Vliotro?", K_FULL)
    assert keyword_route("In which year did thouklith-archive first go live?", K_FULL)
    assert not keyword_route("In which year did thouklith-archive first go live?", K_COUNT)
    order = "Which project started earlier, Project A or Project B?"
    assert keyword_route(order, K_ORDER)
    assert not keyword_route(order, K_COUNT)


def test_targets_follow_the_label_the_type_and_the_gold_queries():
    assert targets({"id": "X009", "type": "cross-note", "sql_friendly": True}, {"X009"}) == {
        "sql_friendly": True, "crossnote_sql": True, "gold_reachable": True}
    assert targets({"id": "F002", "type": "factoid", "sql_friendly": True}, set()) == {
        "sql_friendly": True, "crossnote_sql": False, "gold_reachable": False}


def _rows(cases):
    return [{"corpus": "vault", "router": "classifier", "setting": "s", "primary": True,
             "id": f"Q{i}", "routed_sql": routed, "sql_friendly": label,
             "crossnote_sql": label, "gold_reachable": label, "sql_outcome": outcome,
             "seen_on_test": False, **V}
            for i, (routed, label, outcome) in enumerate(cases)]


CASES = [(True, True, None), (True, False, "no_rows"), (True, False, "unknown"),
         (True, False, "gold_answers"), (False, True, None), (False, False, None)]


def test_confusion_counts_harmless_false_positives_apart():
    assert confusion(_rows(CASES), "sql_friendly") == {
        "tp": 1, "fp": 3, "fn": 1, "tn": 1, "fp_harmless": 2}


def test_the_routing_table_reports_precision_both_ways():
    line = next(r for r in routing_table(_rows(CASES)) if r["target"] == "sql_friendly")
    assert line["precision"] == 0.25
    assert line["precision_n"] == 4
    assert line["recall"] == 0.5
    assert line["recall_n"] == 2
    assert line["precision_excl_harmless"] == 0.5
    assert line["fp_rate"] == 0.75
    assert line["n"] == 6
    assert line["positives"] == 2
    assert line["routed_sql"] == 4
    assert line["code"] == "aaaa111111"
    assert line["precision_low"] == pytest.approx(0.0456, abs=1e-4)


def test_the_h1_rule_reads_the_interval_bounds():
    assert h1_outcome(0.82, 0.95, 0.0, 0.05) == "pass"
    assert h1_outcome(0.60, 0.78, 0.0, 0.05) == "fail"
    assert h1_outcome(0.85, 0.95, 0.11, 0.20) == "fail"
    assert h1_outcome(0.70, 0.90, 0.01, 0.08) == "not_settled"


def test_router_pairs_compare_correct_decisions_on_one_target():
    a = _rows([(True, True, None), (True, False, None), (False, False, None)])
    b = [{**row, "router": "keyword", "routed_sql": False} for row in a]
    (pair,) = router_pairs(a + b, "classifier", "keyword", "gold_reachable")
    # classifier right on Q0 and Q2, keyword right on Q1 and Q2
    assert pair["n"] == 3
    assert pair["diff"] == pytest.approx(0.0)
    assert pair["differing"] == 2
    assert pair["router"] == "classifier"
    assert pair["against"] == "keyword"
    assert pair["metric"] == "routed_correctly"
    assert pair["exploratory"] is True


def _primary_rows(corpus, tp, fp, fn, tn):
    """Primary classifier rows on one corpus with these confusion counts against every
    target, so that each target's line has the same counts."""
    cases = ([(True, True)] * tp + [(True, False)] * fp + [(False, True)] * fn
             + [(False, False)] * tn)
    return [{"corpus": corpus, "router": "classifier", "setting": "p", "primary": True,
             "id": f"{corpus}{i}", "routed_sql": routed, "sql_friendly": label,
             "crossnote_sql": label, "gold_reachable": label, "sql_outcome": "unknown",
             "seen_on_test": False, **V}
            for i, (routed, label) in enumerate(cases)]


def test_h1_sits_on_the_vault_line_with_the_musique_bounds_it_was_read_from():
    # vault: 39 of 44 sent to SQL are labelled, Wilson 0.7602 to 0.9505; 5 of 137
    # negatives sent, 0.0157 to 0.0826. MuSiQue: 94 of 150 sent, 0.5470 to 0.7000.
    vault = _primary_rows("vault", 39, 5, 4, 132)
    lines = routing_table(vault + _primary_rows("musique", 0, 94, 0, 56))
    with_h1 = [r for r in lines if "h1" in r]
    assert [(r["corpus"], r["target"]) for r in with_h1] == [("vault", "sql_friendly")]
    (row,) = with_h1
    assert row["h1"] == "fail"
    assert row["precision_low"] == pytest.approx(0.7602, abs=1e-4)
    assert row["fp_rate_high"] == pytest.approx(0.0826, abs=1e-4)
    assert row["musique_fp_rate_low"] == pytest.approx(0.5470, abs=1e-4)
    assert row["musique_fp_rate_high"] == pytest.approx(0.7000, abs=1e-4)
    assert row["musique_routed_sql"] == 94
    assert row["musique_n"] == 150
    # the guard recomputes h1 from this one row's printed bounds
    assert h1_outcome(row["precision_low"], row["precision_high"],
                      row["musique_fp_rate_low"], row["musique_fp_rate_high"]) == "fail"


def test_h1_is_not_settled_when_no_musique_question_goes_to_sql():
    # MuSiQue 0 of 150: Wilson high 0.0250 clears the bar, but the vault precision
    # low of 0.7602 is under 0.80 while its high of 0.9505 is over it.
    lines = routing_table(_primary_rows("vault", 39, 5, 4, 132)
                          + _primary_rows("musique", 0, 0, 0, 150))
    (row,) = [r for r in lines if "h1" in r]
    assert row["h1"] == "not_settled"
    assert row["musique_routed_sql"] == 0
    assert row["musique_fp_rate_high"] == pytest.approx(0.0250, abs=1e-4)


def test_the_classifier_note_discloses_every_look_at_the_test_questions():
    (line,) = [r for r in routing_table(_rows(CASES)) if r["target"] == "sql_friendly"]
    assert "ghost projects" in line["note"]
    assert "without standardisation" in line["note"]
    assert "2-seed fit was scored on the test questions during the code trial" in line["note"]

"""Composing the routed system from the main run's text2sql and text-arm rows: slots
that count every paid attempt, the fallback rule, the per-question scores, the oracle
and the preconditions that refuse incomplete or mixed inputs. Made-up rows only."""

import pytest
from next_router_toy import (
    CODE,
    QUESTIONS,
    SQL,
    TEXT,
    complete_files,
    error,
    generation,
    good,
)

from lrr.next.router import compose, composed_tables
from lrr.summary_generation import per_question


def test_fallback_reasons_read_only_the_trace():
    trace = compose.fallback_reason
    assert trace({"trace": {"sql": None, "attempts": 1, "query_failed": False}},
                 "trace") == "no_query"
    assert trace({"trace": {"sql": "x", "query_failed": True}}, "trace") == "query_failed"
    assert trace({"trace": {"sql": "x", "rows": 0, "query_failed": False}}, "trace") == "no_rows"
    assert trace({"error": "Boom"}, "trace") == "error"
    assert trace(None, "trace") == "error"
    found = {"trace": {"sql": "x", "rows": 2, "query_failed": False}, "abstained": 1.0}
    assert trace(found, "trace") is None
    assert trace(found, "trace+not_found") == "not_found"


def test_a_slot_keeps_the_last_good_row_and_counts_every_attempt():
    files = {("vault-S", SQL, 0): [error(SQL, 0, "A", 0.001), good(SQL, 0, "A", 1.0, 0.002),
                                   error(SQL, 0, "B", 0.003, interrupted=True),
                                   error(SQL, 0, "B", 0.001)]}
    slots = compose.slots(files, "vault-S", SQL)
    assert slots[0]["A"].row is not None
    assert slots[0]["A"].row["em"] == 1.0
    assert slots[0]["A"].usd == pytest.approx(0.003)
    assert slots[0]["A"].calls == 2
    assert slots[0]["B"].row is not None
    assert slots[0]["B"].row["error"] == "Boom"
    assert "interrupted" not in slots[0]["B"].row
    assert slots[0]["B"].usd == pytest.approx(0.004)


def _pair(sql_rows, text_rows):
    files = {("vault-S", SQL, 0): sql_rows, ("vault-S", TEXT, 0): text_rows}
    return compose.slots(files, "vault-S", SQL), compose.slots(files, "vault-S", TEXT)


def test_a_question_routed_to_sql_falls_back_when_the_query_returns_no_rows():
    sql, text = _pair([good(SQL, 0, "Q", 0.0, 0.002, rows=0)], [good(TEXT, 0, "Q", 1.0, 0.004)])
    (row,) = compose.compose(sql, text, {"Q": True}, "trace", TEXT)
    assert row["em"] == 1.0
    assert row["usd"] == pytest.approx(0.006)
    assert row["source_arms"] == [SQL, TEXT]
    assert row["fallback"] is True
    assert row["fallback_reason"] == "no_rows"
    assert row["llm_calls"] == 2
    assert row["source_code"] == "aaaa111111"


def test_a_question_routed_to_text_uses_the_text_row_alone():
    sql, text = _pair([good(SQL, 0, "Q", 0.0, 0.002, rows=3)], [good(TEXT, 0, "Q", 1.0, 0.004)])
    (row,) = compose.compose(sql, text, {"Q": False}, "trace", TEXT)
    assert row["em"] == 1.0
    assert row["usd"] == pytest.approx(0.004)
    assert row["source_arms"] == [TEXT]
    assert row["route"] == "text"


def test_without_fallback_the_sql_row_stands():
    sql, text = _pair([good(SQL, 0, "Q", 0.0, 0.002, rows=0)], [good(TEXT, 0, "Q", 1.0, 0.004)])
    (row,) = compose.compose(sql, text, {"Q": True}, "trace", TEXT, fallback=False)
    assert row["em"] == 0.0
    assert row["fallback"] is False
    assert row["fallback_reason"] == "no_rows"
    assert row["source_arms"] == [SQL]


def test_the_oracle_takes_the_better_composed_path_not_the_better_raw_arm():
    files = {("vault-S", SQL, 0): [good(SQL, 0, "Q", 1.0, 0.002, rows=2)],
             ("vault-S", SQL, 1): [good(SQL, 1, "Q", 0.0, 0.002, rows=0)],
             ("vault-S", TEXT, 0): [good(TEXT, 0, "Q", 0.0, 0.004)],
             ("vault-S", TEXT, 1): [good(TEXT, 1, "Q", 1.0, 0.004)]}
    sql, text = compose.slots(files, "vault-S", SQL), compose.slots(files, "vault-S", TEXT)
    routed = compose.compose(sql, text, {"Q": True}, "trace", TEXT)
    as_text = compose.compose(sql, text, {"Q": False}, "trace", TEXT)
    raw_sql = compose.compose(sql, text, {"Q": True}, "trace", TEXT, fallback=False)
    assert compose.question_scores(routed, "em") == {"Q": 1.0}
    assert compose.oracle(routed, as_text) == {"Q": 1.0}
    assert compose.question_scores(as_text, "em") == {"Q": 0.5}
    assert compose.question_scores(raw_sql, "em") == {"Q": 0.5}


def test_a_question_no_repeat_answered_scores_zero_as_the_main_summary_does():
    files = {("vault-S", TEXT, r): [error(TEXT, r, "Q", 0.001)] for r in range(3)}
    files |= {("vault-S", SQL, r): [good(SQL, r, "Q", 1.0, 0.001, rows=1)] for r in range(3)}
    sql, text = compose.slots(files, "vault-S", SQL), compose.slots(files, "vault-S", TEXT)
    rows = compose.compose(sql, text, {"Q": False}, "trace", TEXT)
    assert compose.question_scores(rows, "em") == {"Q": 0.0}
    loaded = generation(files)
    never = set(loaded.unanswered[("vault-S", TEXT)])
    assert per_question(loaded.runs[("vault-S", TEXT)], {"Q"}, "em", never) == {"Q": 0.0}


def test_rows_of_two_code_versions_are_refused():
    with pytest.raises(ValueError, match="code"):
        compose.check_same_code([{"code": "abc"}], [{"code": "abd"}])
    assert compose.check_same_code([{"code": "abc"}], [{"code": "abc"}]) == "abc"


def test_rows_that_disagree_with_the_question_file_are_refused():
    questions = [{"id": "Q", "type": "factoid", "subtype": "y", "answer_kind": "entity"}]
    with pytest.raises(ValueError, match="subtype"):
        compose.check_questions([{"id": "Q", "type": "factoid", "subtype": "x",
                                  "answer_kind": "entity"}], questions)


def test_inputs_refuse_an_arm_that_lacks_a_planned_question():
    loaded = generation(complete_files(skip=(SQL, 2, "B")))
    with pytest.raises(ValueError, match="text2sql is not complete"):
        compose.inputs(loaded, TEXT, QUESTIONS)


def test_inputs_give_both_arms_slots_when_complete_and_the_self_check_passes():
    loaded = generation(complete_files())
    sql, text = compose.inputs(loaded, TEXT, QUESTIONS)
    assert sorted(sql) == [0, 1, 2]
    assert sorted(text[2]) == ["A", "B"]
    rows = compose.compose(sql, text, {"A": False, "B": False}, "trace", TEXT)
    check = compose.self_check(loaded, TEXT, rows, QUESTIONS)
    assert check == {"text_arm": TEXT, "n": 2, "em_equal": True, "usd_equal": True,
                     "differing_ids": []}


def test_composed_lines_and_pairs_against_always_text():
    files = complete_files()
    files[("vault-S", SQL, 0)][0] = good(SQL, 0, "A", 0.0, 0.001, rows=0)
    files[("vault-S", TEXT, 0)][1] = good(TEXT, 0, "B", 0.0, 0.002)
    sql, text = compose.slots(files, "vault-S", SQL), compose.slots(files, "vault-S", TEXT)
    base = {"corpus": "vault-S", "text_arm": TEXT, "fallback_rule": "trace", **CODE}
    always = [{**base, "router": "always_text", "setting": "none", **r}
              for r in compose.compose(sql, text, {"A": False, "B": False}, "trace", TEXT)]
    routed = [{**base, "router": "classifier", "setting": "c", **r}
              for r in compose.compose(sql, text, {"A": False, "B": True}, "trace", TEXT)]
    lines = composed_tables.composed_table(always + routed, QUESTIONS)
    line = next(r for r in lines if r["router"] == "classifier" and r["questions"] == "all")
    assert line["n"] == 2
    assert line["em"] == 1.0
    assert line["routed_sql_share"] == 0.5
    assert line["fallback_share"] == 0.0
    text_line = next(r for r in lines if r["router"] == "always_text" and r["questions"] == "all")
    assert text_line["em"] == pytest.approx(5 / 6)
    (pair,) = [p for p in composed_tables.composed_pairs(always + routed, QUESTIONS)
               if p["questions"] == "all" and p["metric"] == "em"]
    assert pair["diff"] == pytest.approx(1 / 6)
    assert pair["differing"] == 1
    assert pair["primary"] is False

import pytest

from lrr import judge_rows


def attempt(i, scores, errors=None, usd=0.01, **more):
    return {"id": i, "type": "factoid", "scores": scores, "errors": errors or {}, "usd": usd,
            **more}


def test_a_retry_keeps_the_earlier_scores_and_fills_in_the_failed_metric():
    rows = [attempt("Q1", {"faithfulness": 0.5, "context_recall": None},
                    {"context_recall": "RuntimeError: x"}, usd=0.002),
            attempt("Q1", {"context_recall": 1.0}, usd=0.001)]
    merged = judge_rows.merge(rows)["Q1"]
    assert merged["scores"] == {"faithfulness": 0.5, "context_recall": 1.0}
    assert merged["errors"] == {}
    assert merged["attempts"] == {"faithfulness": 1, "context_recall": 2}
    assert merged["usd"] == pytest.approx(0.003)
    assert merged["gave_up"] == []


def test_only_failed_metrics_are_graded_again_and_never_a_fourth_time():
    wanted = ("answer_relevancy", "answer_accuracy", "faithfulness")
    assert judge_rows.remaining(wanted, None) == (wanted, ())
    first = attempt("Q1", {"answer_relevancy": 0.9, "answer_accuracy": None, "faithfulness": None},
                    {"answer_accuracy": "E1", "faithfulness": "E1"})
    merged = judge_rows.merge([first])["Q1"]
    assert judge_rows.remaining(wanted, merged) == (("answer_accuracy", "faithfulness"), ())
    second = attempt("Q1", {"answer_accuracy": 1.0, "faithfulness": None}, {"faithfulness": "E2"})
    merged = judge_rows.merge([first, second])["Q1"]
    assert judge_rows.remaining(wanted, merged) == (("faithfulness",), ())
    third = attempt("Q1", {"faithfulness": None}, {"faithfulness": "E3"})
    merged = judge_rows.merge([first, second, third])["Q1"]
    assert judge_rows.remaining(wanted, merged) == ((), ("faithfulness",))
    assert merged["gave_up"] == ["faithfulness"]
    assert merged["errors"] == {"faithfulness": "E3"}
    assert merged["scores"] == {"answer_relevancy": 0.9, "answer_accuracy": 1.0,
                                "faithfulness": None}
    assert merged["usd"] == pytest.approx(0.03)


def test_a_metric_that_came_back_without_a_value_is_final():
    merged = judge_rows.merge([attempt("Q1", {"faithfulness": None})])["Q1"]
    assert judge_rows.remaining(("faithfulness",), merged) == ((), ())
    assert merged["scores"] == {"faithfulness": None}


def test_a_later_error_does_not_replace_a_score():
    rows = [attempt("Q1", {"faithfulness": 0.5}),
            attempt("Q1", {"faithfulness": None}, {"faithfulness": "E"})]
    merged = judge_rows.merge(rows)["Q1"]
    assert (merged["scores"], merged["errors"]) == ({"faithfulness": 0.5}, {})


def test_what_each_metric_was_shown_is_merged_across_attempts():
    rows = [attempt("Q1", {"answer_accuracy": None}, {"answer_accuracy": "E"},
                    seen={"answer_accuracy": "answer"}, parsed=True),
            attempt("Q1", {"faithfulness": 1.0}, seen={"faithfulness": "reply"}, parsed=True)]
    merged = judge_rows.merge(rows)["Q1"]
    assert merged["seen"] == {"answer_accuracy": "answer", "faithfulness": "reply"}
    assert merged["parsed"] is True


def test_answer_accuracy_sees_the_parsed_answer_and_the_other_metrics_the_whole_reply():
    reply = "The note says Kofi works there.\nANSWER: Zaetroth Office"
    inputs = judge_rows.JudgeInputs("Q?", reply, "reference", ["ctx"])
    assert inputs.parsed is True
    assert judge_rows.response(inputs, "answer_accuracy") == ("Zaetroth Office", "answer")
    assert judge_rows.response(inputs, "faithfulness") == (reply, "reply")
    assert judge_rows.response(inputs, "answer_relevancy") == (reply, "reply")


def test_a_reply_without_an_answer_line_is_shown_whole_and_marked_unparsed():
    inputs = judge_rows.JudgeInputs("Q?", "I think it is Zaetroth.", "reference", ["ctx"])
    assert inputs.parsed is False
    assert judge_rows.response(inputs, "answer_accuracy") == ("I think it is Zaetroth.", "reply")
    empty = judge_rows.JudgeInputs("Q?", "Nothing found.\nANSWER:", "reference", ["ctx"])
    assert empty.parsed is True  # the line is there, as exact match sees it
    assert judge_rows.response(empty, "answer_accuracy") == ("Nothing found.\nANSWER:", "reply")


def generated(arm="bm25", kind="entity", contexts=("c1",), **more):
    return {"arm": arm, "answer_kind": kind, "context_ids": list(contexts), **more}


def test_context_precision_is_left_out_where_the_contexts_are_not_a_ranking():
    assert judge_rows.wanted_metrics(generated("agentic_vault", ranked=False), sampled=False) == (
        "answer_relevancy", "answer_accuracy", "faithfulness", "context_recall")
    assert judge_rows.wanted_metrics(generated("bm25", ranked=True), sampled=False) == (
        "answer_relevancy", "answer_accuracy", "faithfulness", "context_precision",
        "context_recall")

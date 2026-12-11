import pytest

from lrr import judge_cost
from lrr.judge_rows import JudgeInputs

EVERY = ("answer_relevancy", "answer_accuracy", "faithfulness", "context_precision",
         "context_recall")


def test_every_call_a_row_can_make_is_counted_with_its_rendered_prompt():
    # Empty inputs leave only the ragas 0.4.4 prompt templates, counted with o200k_base.
    empty = JudgeInputs("", "", "", [""])
    prompts = judge_cost.prompt_tokens(empty, EVERY, max_tokens=4096)
    assert prompts == {
        "answer_relevancy": [427, 427, 427],  # strictness 3: three generated questions
        "answer_accuracy": [505, 530],         # two judge prompts
        "faithfulness": [343, 677 + 4096],     # statements, then NLI over at most a full reply
        "context_precision": [876],            # one call per context
        "context_recall": [1226],
    }


def test_context_precision_makes_one_call_per_context():
    inputs = JudgeInputs("", "", "", ["", "", ""])
    assert judge_cost.prompt_tokens(inputs, ("context_precision",), 4096) == {
        "context_precision": [876, 876, 876]}


def test_a_row_reserves_its_prompts_and_a_full_reply_for_every_call():
    empty = JudgeInputs("", "", "", [""])
    prompts = 427 * 3 + 505 + 530 + 343 + 677 + 4096 + 876 + 1226
    # gpt-5.4-nano: $0.20 per million input tokens, $1.25 per million output tokens
    expected = (prompts * 0.20 + 9 * 4096 * 1.25) / 1e6
    assert judge_cost.row_bound("gpt-5.4-nano", empty, EVERY, 4096) == pytest.approx(expected)
    assert expected == pytest.approx(0.0479868)


def test_the_bound_grows_with_the_context_shown():
    small = JudgeInputs("Q?", "reply", "reference", ["short"])
    large = JudgeInputs("Q?", "reply", "reference", ["word " * 1000])
    assert (judge_cost.row_bound("gpt-5.4-nano", large, ("context_recall",), 4096)
            - judge_cost.row_bound("gpt-5.4-nano", small, ("context_recall",), 4096)
            ) == pytest.approx(999 * 0.20 / 1e6, rel=0.01)

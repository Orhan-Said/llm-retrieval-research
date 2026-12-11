"""What one judged row reserves against the spend cap before it is graded.

The bound renders every prompt the row's metrics send, with the row's own text,
through the same ragas 0.4.4 prompt classes the metrics use, counts the tokens,
and prices each call as if the judge wrote a full `max_tokens` reply. The calls
per metric are read from ragas/metrics/collections/*/metric.py:

  faithfulness        2: statements from the reply, then a verdict per statement
                      against the joined contexts (the statements are bounded by
                      the first call's reply, so by max_tokens)
  answer_relevancy    strictness = 3 generated questions (ragas default, used here)
  context_precision   1 per context
  context_recall      1 over the joined contexts
  answer_accuracy     2 judge prompts (the second with the answers swapped)

Not counted, so the bound can be low: the JSON schema that instructor adds to
each prompt, instructor's own retries on a reply that fails validation, and
answer_accuracy's retries on an invalid rating (up to 5 per judge prompt). The
caller reserves the larger of this bound and the most a row has cost so far, as
answer runs do (lrr.budget.Estimate), and the budget's module docstring says what
that does and does not guarantee.
"""

from __future__ import annotations

from ragas.metrics.collections.answer_accuracy import util as accuracy
from ragas.metrics.collections.answer_relevancy import util as relevancy
from ragas.metrics.collections.context_precision import util as precision
from ragas.metrics.collections.context_recall import util as recall
from ragas.metrics.collections.faithfulness import util as faithful

from lrr.corpus import count_tokens
from lrr.judge_rows import JudgeInputs, response
from lrr.prices import cost

STRICTNESS = 3  # AnswerRelevancy's default (answer_relevancy/metric.py:71), not overridden


def _faithfulness(inputs: JudgeInputs, max_tokens: int) -> list[int]:
    reply, _ = response(inputs, "faithfulness")
    statements = faithful.StatementGeneratorPrompt().to_string(
        faithful.StatementGeneratorInput(question=inputs.question, answer=reply))
    verdicts = faithful.NLIStatementPrompt().to_string(
        faithful.NLIStatementInput(context="\n".join(inputs.contexts), statements=[]))
    return [count_tokens(statements), count_tokens(verdicts) + max_tokens]


def _answer_relevancy(inputs: JudgeInputs, _max_tokens: int) -> list[int]:
    reply, _ = response(inputs, "answer_relevancy")
    prompt = relevancy.AnswerRelevancePrompt().to_string(
        relevancy.AnswerRelevanceInput(response=reply))
    return [count_tokens(prompt)] * STRICTNESS


def _context_precision(inputs: JudgeInputs, _max_tokens: int) -> list[int]:
    template = precision.ContextPrecisionPrompt()
    return [count_tokens(template.to_string(precision.ContextPrecisionInput(
        question=inputs.question, context=context, answer=inputs.reference)))
        for context in inputs.contexts]


def _context_recall(inputs: JudgeInputs, _max_tokens: int) -> list[int]:
    prompt = recall.ContextRecallPrompt().to_string(recall.ContextRecallInput(
        question=inputs.question, context="\n".join(inputs.contexts),
        answer=inputs.reference))
    return [count_tokens(prompt)]


def _answer_accuracy(inputs: JudgeInputs, _max_tokens: int) -> list[int]:
    answer, _ = response(inputs, "answer_accuracy")
    first = accuracy.AnswerAccuracyJudge1Prompt().to_string(accuracy.AnswerAccuracyInput(
        query=inputs.question, user_answer=answer, reference_answer=inputs.reference))
    second = accuracy.AnswerAccuracyJudge2Prompt().to_string(accuracy.AnswerAccuracyInput(
        query=inputs.question, user_answer=inputs.reference, reference_answer=answer))
    return [count_tokens(first), count_tokens(second)]


CALLS = {"faithfulness": _faithfulness, "answer_relevancy": _answer_relevancy,
         "context_precision": _context_precision, "context_recall": _context_recall,
         "answer_accuracy": _answer_accuracy}


def prompt_tokens(inputs: JudgeInputs, wanted: tuple[str, ...],
                  max_tokens: int) -> dict[str, list[int]]:
    """Per metric, the prompt tokens of each call it makes on the normal path."""
    return {metric: CALLS[metric](inputs, max_tokens) for metric in wanted}


def row_bound(model: str, inputs: JudgeInputs, wanted: tuple[str, ...],
              max_tokens: int) -> float:
    """USD for every call's prompt plus a full max_tokens reply to each."""
    calls = [tokens for per_metric in prompt_tokens(inputs, wanted, max_tokens).values()
             for tokens in per_metric]
    return sum(cost(model, tokens, 0, 0, max_tokens) for tokens in calls)

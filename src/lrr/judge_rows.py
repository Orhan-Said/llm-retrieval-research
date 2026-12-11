"""What the judge grades for a row, what text each metric sees, and how the
attempts recorded for a row add up. Kept apart from lrr.judge so the summaries
can merge judge rows without importing ragas.

A judge file is append-only: each attempt at a row writes the metrics it tried,
with their scores, errors and cost. A rerun grades only the metrics that have no
result yet, and stops after MAX_ATTEMPTS failures of a metric, so a metric that
keeps failing (a truncated structured reply, say) is not paid for on every resume
and the row says it was given up. A metric that came back without a value (Ragas
returns NaN when, for instance, a reply yields no statements) has a result: it is
final, not retried.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lrr.prompts import parse_answer
from lrr.sampling import stratified

MAX_ATTEMPTS = 3
LONG_CONTEXT_SAMPLE = 40  # answers on which the long-context arm gets faithfulness
ANSWER = ("answer_relevancy", "answer_accuracy")
CONTEXT = ("faithfulness", "context_precision", "context_recall")
# Metrics that grade the generator's text. answer_accuracy grades the parsed
# answer, the same text exact match scores; the others grade the whole reply,
# since they judge the claims and the focus of everything the model wrote.
SEES_ANSWER = ("answer_accuracy",)
SEES_REPLY = ("faithfulness", "answer_relevancy")


@dataclass(frozen=True)
class JudgeInputs:
    question: str
    reply: str
    reference: str
    contexts: list[str] = field(default_factory=list)

    @property
    def answer(self) -> str | None:
        return parse_answer(self.reply)

    @property
    def parsed(self) -> bool:
        """As in the generation row: True when the reply has an ANSWER line."""
        return self.answer is not None


def response(inputs: JudgeInputs, metric: str) -> tuple[str, str]:
    """The text `metric` grades, and which text it is ("answer" or "reply"). A reply
    with no usable ANSWER line is graded whole, and says so."""
    if metric in SEES_ANSWER and inputs.answer:
        return inputs.answer, "answer"
    return inputs.reply, "reply"


def wanted_metrics(row: dict, sampled: bool) -> tuple[str, ...]:
    """Which metrics make sense for a generated row.

    Unanswerable questions have no reference. Arms that retrieve nothing get the
    answer metrics only. The long-context arm's context is the corpus, so only
    faithfulness says anything about it, and only on a sample. Context precision
    rewards useful contexts placed first, so it is left out where the contexts are
    not a ranking (the agents' tool outputs, in call order)."""
    if row["answer_kind"] == "none":
        return ()
    if not row["context_ids"]:
        return ANSWER
    if row["arm"] == "long_context":
        return (*ANSWER, "faithfulness") if sampled else ANSWER
    context = CONTEXT if row.get("ranked", True) else tuple(
        m for m in CONTEXT if m != "context_precision")
    return (*ANSWER, *context)


def answerable_ids(questions: list[dict], size: int) -> set[str] | None:
    """The first `size` answerable questions of the balanced order (lrr.sampling),
    the same in every arm and on every run; None when size is 0 (no limit)."""
    if not size:
        return None
    return {q["id"] for q in stratified([q for q in questions if q["answer_kind"] != "none"],
                                        size)}


def plan_of(attempt: dict) -> tuple[int, int]:
    """The --limit and --long-context-sample an attempt was made under (lrr.judge);
    an attempt from before rows recorded them was a run over every row."""
    return (int(attempt.get("limit") or 0),
            int(attempt.get("long_context_sample", LONG_CONTEXT_SAMPLE)))


def _absorb(merged: dict, attempt: dict) -> dict:
    """`merged` with one more attempt folded in; neither argument is changed."""
    scores, errors = dict(merged["scores"]), dict(merged["errors"])
    attempts = dict(merged["attempts"])
    for metric, value in attempt.get("scores", {}).items():
        attempts[metric] = attempts.get(metric, 0) + 1
        failed = metric in attempt.get("errors", {})
        if not failed:
            scores[metric] = value
            errors.pop(metric, None)
        elif metric not in scores or metric in errors:  # a result already in hand stays
            scores[metric] = None
            errors[metric] = attempt["errors"][metric]
    return {**merged, **{k: v for k, v in attempt.items() if k not in ("scores", "errors")},
            "scores": scores, "errors": errors, "attempts": attempts,
            "usd": merged["usd"] + float(attempt.get("usd") or 0.0),
            "seen": {**merged["seen"], **attempt.get("seen", {})},
            "plans": sorted({*merged["plans"], plan_of(attempt)}),
            "gave_up": sorted(m for m in errors if attempts[m] >= MAX_ATTEMPTS)}


def merge(rows: list[dict]) -> dict[str, dict]:
    """One row per question id: every metric's result or last error, the attempts
    per metric, the usd of every attempt, failed ones included, and every plan
    (plan_of) the row was graded under. The order of the attempts does not
    change any of these."""
    out: dict[str, dict] = {}
    for attempt in rows:
        empty = {"scores": {}, "errors": {}, "attempts": {}, "usd": 0.0, "seen": {},
                 "gave_up": [], "plans": []}
        out[attempt["id"]] = _absorb(out.get(attempt["id"], empty), attempt)
    return out


def remaining(wanted: tuple[str, ...], merged: dict | None) -> tuple[tuple[str, ...],
                                                                     tuple[str, ...]]:
    """The metrics still to grade, and those given up after MAX_ATTEMPTS failures."""
    if merged is None:
        return wanted, ()
    errors, attempts = merged["errors"], merged["attempts"]
    open_ = [m for m in wanted if m not in merged["scores"] or m in errors]
    gave_up = tuple(m for m in open_ if attempts.get(m, 0) >= MAX_ATTEMPTS)
    return tuple(m for m in open_ if m not in gave_up), gave_up

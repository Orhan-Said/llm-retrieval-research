"""Grade generated answers with Ragas, using a judge from another vendor.

    python -m lrr.judge --corpus vault-S --arms bm25 hybrid --repeat 0 --max-usd 3

Five metrics from ragas.metrics.collections (ragas 0.4.4), where they apply:
  faithfulness        are the reply's claims supported by the retrieved context
  answer_relevancy    does the reply address the question
  context_precision   are the useful contexts ranked first (the variant that uses
                      the reference answer; only for arms whose contexts are ranked)
  context_recall      can the reference answer be attributed to the context
  answer_accuracy     does the parsed answer agree with the reference answer

What each metric sees: answer_accuracy grades the text after the last ANSWER:
line, the same text exact match scores, so the two can be compared; faithfulness
and answer_relevancy grade the whole reply. A reply with no ANSWER line is graded
whole. Every judged row records this in `seen` and `parsed`.

Questions with no answer in the corpus have no reference to compare with, so they
get no Ragas scores; abstention on them is scored exactly in the run itself. Which
metric applies to which row is lrr.judge_rows.wanted_metrics.

`--max-usd` caps the usd recorded in this invocation's judge files (this corpus,
repeat and judge model, the arms named), earlier invocations and failed attempts
included. A row starts only when its reservation fits beside the rows in flight
(lrr.budget); the reservation is the larger of the row's bound (lrr.judge_cost)
and the most a row has cost in this run. A rerun grades only the metrics that have
no result yet, at most three times each (lrr.judge_rows). A grade cancelled after
it paid for calls (Ctrl-C) leaves a row with no scores, marked `interrupted`, so
its spend counts against the next invocation's cap. A run that stopped at the cap
with rows left prints one line saying how many of which arms, and exits with
status 3. Every judged row records the run's `limit` and `long_context_sample`,
from which lrr.summary_judge works out which rows were meant to be judged; each
arm an invocation takes on also adds them to plans_path(), so an arm the cap kept
from writing any row still shows as planned and incomplete.

`--limit N` judges a fixed sample of N answerable questions, stratified by type,
family and subtype (lrr.sampling): the same questions in every arm and on every run.
The second-judge agreement run uses it.
"""

from __future__ import annotations

import argparse
import asyncio
import math
from dataclasses import dataclass, field
from pathlib import Path

from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerAccuracy,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from lrr.arms.simple import WHOLE_CORPUS, corpus_text
from lrr.budget import Budget, Estimate, cap_text, open_budget
from lrr.corpus import ROOT, load_documents, load_questions
from lrr.embed import EMBEDDERS, device
from lrr.judge_client import METER, SerialEmbeddings, Usage, metered_client
from lrr.judge_cost import row_bound
from lrr.judge_rows import (
    LONG_CONTEXT_SAMPLE,
    SEES_ANSWER,
    SEES_REPLY,
    JudgeInputs,
    answerable_ids,
    merge,
    remaining,
    response,
    wanted_metrics,
)
from lrr.llm import GENERATOR
from lrr.prices import check_independent
from lrr.store import ContextStore, append_row, read_rows

GENERATED = ROOT / "results" / "raw" / "generation"
OUT = ROOT / "results" / "raw" / "judge"
JUDGE = "gpt-5.4-nano"
MAX_TOKENS = 4096
BUDGET_STOP = 3  # exit status of a run that stopped at its spend cap with rows left

__all__ = ["Grader", "Usage", "judge_file", "main_async", "wanted_metrics"]


@dataclass
class Grader:
    model: str = JUDGE
    metrics: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_independent(GENERATOR, self.model)  # before anything is loaded or sent
        llm = llm_factory(self.model, provider="openai", client=metered_client(),
                          max_tokens=MAX_TOKENS)
        hub, revision, _ = EMBEDDERS["bge-base"]
        embeddings = SerialEmbeddings(model=hub, device=device(), revision=revision)
        self.metrics = {
            "faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
            "context_precision": ContextPrecision(llm=llm),
            "context_recall": ContextRecall(llm=llm),
            "answer_accuracy": AnswerAccuracy(llm=llm),
        }

    async def grade(self, inputs: JudgeInputs, wanted: tuple[str, ...],
                    meters: dict[str, Usage] | None = None) -> dict:
        """One attempt's scores for the `wanted` metrics. A metric that fails is
        recorded as an error, not as zero. `meters`, when given, is filled as the
        calls are made, so a caller can charge a grade that is cancelled halfway."""
        meters = {} if meters is None else meters
        q, contexts, ref = inputs.question, inputs.contexts, inputs.reference
        arguments = {
            "faithfulness": {"user_input": q, "retrieved_contexts": contexts},
            "answer_relevancy": {"user_input": q},
            "context_precision": {"user_input": q, "reference": ref,
                                  "retrieved_contexts": contexts},
            "context_recall": {"user_input": q, "retrieved_contexts": contexts,
                               "reference": ref},
            "answer_accuracy": {"user_input": q, "reference": ref},
        }
        graded_text = (*SEES_ANSWER, *SEES_REPLY)
        for name in graded_text:
            arguments[name]["response"] = response(inputs, name)[0]

        async def one(name: str) -> tuple[str, float | None, str, Usage]:
            meter = meters.setdefault(name, Usage())
            METER.set(meter)
            try:
                value = float((await self.metrics[name].ascore(**arguments[name])).value)
                return name, (None if math.isnan(value) else value), "", meter
            except Exception as error:  # noqa: BLE001 - kept in the row and counted
                return name, None, f"{type(error).__name__}: {error}"[:300], meter

        results = await asyncio.gather(*(asyncio.create_task(one(n)) for n in wanted))
        return {
            "scores": {name: value for name, value, _, _ in results},
            "errors": {name: error for name, _, error, _ in results if error},
            "usage": {name: vars(meter) for name, _, _, meter in results},
            "usd": sum(meter.usd(self.model) for _, _, _, meter in results),
            "seen": {name: response(inputs, name)[1] for name in wanted if name in graded_text},
            "parsed": inputs.parsed,
        }


def source_path(corpus: str, arm: str, repeat: int) -> Path:
    return GENERATED / f"{corpus}__{arm}__r{repeat}.jsonl"


def target_path(corpus: str, arm: str, repeat: int, model: str) -> Path:
    return OUT / f"{corpus}__{arm}__r{repeat}__{model}.jsonl"


def plans_path() -> Path:
    """One line per arm an invocation took on: what it was meant to grade. In a
    folder of its own, since every .jsonl file beside the judge files is read as one."""
    return OUT / "plans" / "invocations.jsonl"


def interrupted_row(head: dict, stop: BaseException, meters: dict[str, Usage],
                    model: str) -> dict:
    """A grade stopped from outside (Ctrl-C, cancellation), written so the next
    invocation's cap counts what it paid. It holds no scores, so merging it uses
    up no attempt and the next run grades the row again."""
    return head | {"scores": {}, "errors": {}, "interrupted": type(stop).__name__,
                   "usage": {name: vars(m) for name, m in meters.items()},
                   "usd": sum(m.usd(model) for m in meters.values())}


def plan(rows: list[dict], history: dict[str, dict], sample: set[str],
         counts: dict) -> list[tuple[dict, tuple[str, ...]]]:
    """The rows with metrics left to grade, each with those metrics; counts the rest."""
    todo = []
    for row in rows:
        wanted = wanted_metrics(row, row["id"] in sample)
        if not wanted:
            counts["not_applicable"] += 1
            continue
        left, gave_up = remaining(wanted, history.get(row["id"]))
        counts["gave_up"] += bool(gave_up)
        if left:
            todo.append((row, left))
        else:
            counts["already"] += 1
    return todo


async def judge_file(grader: Grader, corpus: str, arm: str, repeat: int, ids: set[str] | None,
                     budget: Budget, concurrency: int, sample: set[str],
                     stamp: dict | None = None) -> dict:
    """Grade the generated rows of one file; every judged row carries `stamp` (the
    run's --limit and --long-context-sample), from which lrr.summary_judge works
    out which rows were meant to be judged."""
    target = target_path(corpus, arm, repeat, grader.model)
    questions = {q["id"]: q for q in load_questions(corpus)}
    contexts = ContextStore(GENERATED / f"contexts__{corpus}.jsonl")
    rows = [r for r in read_rows(source_path(corpus, arm, repeat))
            if not r.get("error") and (ids is None or r["id"] in ids)]
    counts = {"graded": 0, "with_errors": 0, "skipped_budget": 0, "already": 0,
              "not_applicable": 0, "gave_up": 0}
    todo = plan(rows, merge(read_rows(target)), sample, counts)
    gate = asyncio.Semaphore(concurrency)
    estimate = Estimate(0.0)  # the bound per row comes first; this adds the largest seen
    whole = ""

    def shown(row: dict) -> list[str]:
        nonlocal whole
        texts = [contexts.get(c) for c in row["context_ids"]]
        if texts == [WHOLE_CORPUS]:
            whole = whole or corpus_text(load_documents(corpus))
            return [whole]
        return texts

    async def one(row: dict, wanted: tuple[str, ...]) -> None:
        async with gate:
            q = questions[row["id"]]
            inputs = JudgeInputs(q["question"], row["reply"], q["reference"], shown(row))
            amount = max(row_bound(grader.model, inputs, wanted, MAX_TOKENS), estimate.amount())
            token = await budget.reserve(amount)
            if token is None:
                counts["skipped_budget"] += 1
                return
            head = {"corpus": corpus, "arm": arm, "repeat": repeat, "id": row["id"],
                    "type": row["type"], "judge": grader.model, **(stamp or {})}
            meters: dict[str, Usage] = {}
            try:
                graded = await grader.grade(inputs, wanted, meters)
            except BaseException as stop:  # cancelled: record what was paid, then stop
                paid = interrupted_row(head, stop, meters, grader.model)
                budget.settle(token, paid["usd"])
                if any(m.calls for m in meters.values()):  # synchronous: done while cancelling
                    append_row(target, paid)
                raise
            budget.settle(token, graded["usd"])
            estimate.observe(graded["usd"])
            counts["graded"] += 1
            counts["with_errors"] += bool(graded["errors"])
            append_row(target, head | graded)

    await asyncio.gather(*(one(row, wanted) for row, wanted in todo))
    return counts


def answerable_sample(corpus: str, size: int) -> set[str] | None:
    """A fixed sample of answerable question ids (lrr.judge_rows.answerable_ids);
    None when size is 0 (no limit). A larger sample contains a smaller one."""
    return answerable_ids(load_questions(corpus), size)


def faithfulness_sample(corpus: str, size: int) -> set[str]:
    """The questions on which the long-context arm gets faithfulness."""
    return answerable_sample(corpus, size) or set()


async def main_async(args: argparse.Namespace) -> dict[str, int]:
    """Grades every arm; returns how many rows of each arm the cap kept from starting."""
    grader = Grader(args.judge)
    paths = [target_path(args.corpus, arm, args.repeat, grader.model) for arm in args.arms]
    budget = open_budget(args.max_usd, paths)
    ids = answerable_sample(args.corpus, args.limit)
    sample = faithfulness_sample(args.corpus, args.long_context_sample)
    stamp = {"limit": args.limit, "long_context_sample": args.long_context_sample}
    skipped: dict[str, int] = {}
    for arm in args.arms:
        append_row(plans_path(), {"corpus": args.corpus, "arm": arm, "repeat": args.repeat,
                                  "judge": grader.model} | stamp)
        counts = await judge_file(grader, args.corpus, arm, args.repeat, ids, budget,
                                  args.concurrency, sample, stamp)
        if counts["skipped_budget"]:
            skipped[arm] = counts["skipped_budget"]
        print(f"{arm:16} r{args.repeat} {counts} spent=${budget.spent:.4f}", flush=True)
    if skipped:
        print(stopped_line(skipped, args.max_usd), flush=True)
    return skipped


def stopped_line(skipped: dict[str, int], cap: float) -> str:
    """The one line a run stopped at its cap ends with: how many of which arms."""
    arms = ", ".join(f"{name} {count}" for name, count in skipped.items())
    return (f"Stopped at the spend cap of {cap_text(cap)}: {sum(skipped.values())} rows not "
            f"started. Skipped: {arms}. Run the same command again with a higher "
            "--max-usd to resume; metrics already graded are not paid for again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="vault-S")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--judge", default=JUDGE)
    parser.add_argument("--limit", type=int, default=0,
                        help="a fixed sample of N answerable questions, stratified by type, "
                             "family and subtype, the same in every arm (0: every row)")
    parser.add_argument("--long-context-sample", type=int, default=LONG_CONTEXT_SAMPLE)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-usd", type=float, required=True,
                        help="cap on the usd recorded in this run's judge files, earlier "
                             "runs and failed attempts included")
    args = parser.parse_args()
    skipped = asyncio.run(main_async(args))
    if skipped:  # a non-zero exit, so a script stops before it summarises a partial run
        raise SystemExit(BUDGET_STOP)


if __name__ == "__main__":
    main()

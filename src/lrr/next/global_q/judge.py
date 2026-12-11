"""A second grade for the theme answers: Ragas `answer_accuracy` from the study's judge.

    python -m lrr.next.global_q.judge --corpus vault-S --max-usd 4.00

The theme questions (GT01 to GT04) are graded on repeat 0 of every arm, against their
reference sentence, by `lrr.judge.Grader` with the study's judge (gpt-5.4-nano, OpenAI).
The judge must come from another vendor family than the generator:
`lrr.prices.check_independent` is called before anything is built or sent (the
Grader checks it again). Each row is reserved at `lrr.judge_cost.row_bound`, every call
at its prompt plus a full reply, and settled at the metered cost. Rows go to
`judge__<corpus>__<arm>__r0__<judge>`; a rerun grades only the rows with no score yet.
The matcher's score stays the primary score of a theme question.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable

from lrr.budget import Budget, Estimate
from lrr.judge_client import Usage
from lrr.judge_cost import row_bound
from lrr.judge_rows import JudgeInputs
from lrr.llm import GENERATOR, Call
from lrr.next.common import append_row, read_rows, run_base
from lrr.next.global_q import paid, questions
from lrr.next.global_q.run import ARMS, answers_name
from lrr.next.global_q.settings import JUDGE, SLUG
from lrr.prices import check_independent

WANTED = ("answer_accuracy",)
JUDGE_MAX_TOKENS = 4096  # lrr.judge.MAX_TOKENS; a test checks the two agree
THEME = "theme"


def judge_name(corpus: str, arm: str, model: str) -> str:
    return f"judge__{corpus}__{arm}__r0__{model}"


def theme_rows(corpus: str, arm: str, qs: dict[str, dict]) -> list[dict]:
    """The scored theme answers of repeat 0."""
    return [row for row in read_rows(SLUG, answers_name(corpus, arm, 0))
            if not row.get("error") and qs.get(row["id"], {}).get("kind") == THEME]


def inputs_of(row: dict, q: dict) -> JudgeInputs:
    return JudgeInputs(question=q["question"], reply=row["reply"], reference=q["reference"])


def make_grader(model: str):  # the Grader builds a metered OpenAI client; tests patch this
    from lrr.judge import Grader

    return Grader(model)


async def judge_arm(corpus: str, arm: str, qs: dict[str, dict], budget: Budget,
                    concurrency: int, grader, model: str, base: dict, limit: int
                    ) -> dict[str, int]:
    name = judge_name(corpus, arm, model)
    # A metric that failed leaves {"answer_accuracy": None}: that row is graded again.
    done = {r["id"] for r in read_rows(SLUG, name)
            if (r.get("scores") or {}).get("answer_accuracy") is not None}
    todo = [r for r in theme_rows(corpus, arm, qs) if r["id"] not in done]
    todo = todo[:limit] if limit else todo
    meters: dict[str, dict[str, Usage]] = {}

    def head(row: dict) -> dict:
        return {"corpus": corpus, "arm": arm, "repeat": 0, "id": row["id"], "judge": model,
                "answer": row.get("answer"), "primary": row.get("primary")}

    async def work(row: dict) -> dict:
        found = await grader.grade(inputs_of(row, qs[row["id"]]), WANTED,
                                   meters.setdefault(row["id"], {}))
        return head(row) | found | base

    def failed(row: dict, error: BaseException, calls: list[Call]) -> dict:
        usd = sum(m.usd(model) for m in meters.get(row["id"], {}).values())
        return head(row) | paid.failure(error, calls) | {"scores": {}, "usd": usd} | base

    bound = max((row_bound(model, inputs_of(r, qs[r["id"]]), WANTED, JUDGE_MAX_TOKENS)
                 for r in todo), default=0.0)
    counts = await paid.run_units(todo, work, failed, lambda row: append_row(SLUG, name, row),
                                  budget, Estimate(bound), concurrency)
    return counts | {"already": len(done)}


async def judge_rows(corpus: str, arms: list[str], budget: Budget, concurrency: int = 8,
                     generator: str = GENERATOR, model: str = JUDGE, limit: int = 0,
                     grader_for: Callable[[str], object] | None = None) -> dict[str, int]:
    """Grades every arm's theme rows; returns how many the cap kept from starting."""
    check_independent(generator, model)  # before any key is read or client built
    grader = (grader_for or make_grader)(model)
    by_id = {q["id"]: q for q in questions.load(corpus)}
    base = run_base(limit=limit, wanted=list(WANTED))
    skipped: dict[str, int] = {}
    for arm in arms:
        counts = await judge_arm(corpus, arm, by_id, budget, concurrency, grader, model,
                                 base, limit)
        if counts["skipped_budget"]:
            skipped[arm] = counts["skipped_budget"]
        print(f"judge {corpus} {arm} {counts} spent=${budget.spent:.4f}", flush=True)
    return skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--limit", type=int, default=0, help="the first N theme rows per arm")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-usd", type=float, required=True,
                        help="the stage cap, counted over every paid file of the corpus")
    args = parser.parse_args()
    paid.refuse_uncommitted()
    check_independent(GENERATOR, JUDGE)
    paid.require_keys(paid.JUDGE_KEY)
    budget = paid.stage_budget(args.corpus, args.max_usd)
    skipped = asyncio.run(judge_rows(args.corpus, args.arms, budget, args.concurrency,
                                     limit=args.limit))
    if skipped:
        print(paid.stopped_units(skipped, args.max_usd, "grades"), flush=True)
        raise SystemExit(paid.BUDGET_STOP)


if __name__ == "__main__":
    main()

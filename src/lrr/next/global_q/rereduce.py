"""The reduce-cap sensitivity run: the reduce step again at 8,000 tokens of points.

    python -m lrr.next.global_q.rereduce --corpus vault-L --max-usd 8.00

For every map-reduce answer row whose stored points total more than
REDUCE_SENSITIVITY tokens, the reduce call is made again from the points in its trace
(`arms.rereduce`, one call, no map calls), with the same ranking and a cap of 8,000
tokens. A row at or under that size would give the same prompt, so it is copied
without a call, with `usd` 0 and `copied: true`, so that the `_rc8k` arm covers every
question. Rows go to `answers__<corpus>__<arm>_rc8k__r<repeat>`; a rerun redoes only
the rows with no good row yet. The stage cap counts these files with the answers.
"""

from __future__ import annotations

import argparse
import asyncio
import time

from lrr.arms.base import Outcome
from lrr.budget import Budget, Estimate
from lrr.corpus import count_tokens
from lrr.estimates import Prompt, question_cost
from lrr.llm import Call
from lrr.next.common import append_row, raw_names, raw_path, read_rows, run_base
from lrr.next.global_q import arms, paid, questions
from lrr.next.global_q.prompts import REDUCE
from lrr.next.global_q.run import answer_row, answers_name
from lrr.next.global_q.settings import (
    BM25_MR,
    PRIMARY_ARMS,
    REDUCE_SENSITIVITY,
    REREDUCE_SUFFIX,
    SLUG,
    SOURCE_MR,
    SWEEP_ARMS,
)
from lrr.run_generation import error_row
from lrr.store import ContextStore

MAP_REDUCE_ARMS = tuple(arm for arm in (*PRIMARY_ARMS, *SWEEP_ARMS)
                        if arm.startswith("gq_community_") or arm in (BM25_MR, SOURCE_MR))
WRAPPER = 20  # tokens around the points and the question, as costs.WRAPPER rounds up


def stored_tokens(row: dict) -> int:
    trace = row.get("trace") or {}
    return int(trace.get("point_tokens", 0)) + int(trace.get("point_tokens_dropped", 0))


def sources(corpus: str) -> list[tuple[str, int]]:
    """(arm, repeat) of every map-reduce answer file of the corpus."""
    out = []
    for name in raw_names(SLUG, f"answers__{corpus}__"):
        _, _, arm, repeat = name.split("__")
        if arm in MAP_REDUCE_ARMS:
            out.append((arm, int(repeat.removeprefix("r"))))
    return sorted(out)


def first_estimate(qs: list[dict]) -> float:
    """One reduce call over a full 8,000-token cap of points, at MAX_TOKENS of output."""
    longest = max((count_tokens(q["question"]) for q in qs), default=0)
    fresh = count_tokens(REDUCE) + REDUCE_SENSITIVITY + longest + WRAPPER
    return question_cost([Prompt(fresh)])


async def rereduce_file(corpus: str, arm: str, repeat: int, qs: dict[str, dict],
                        budget: Budget, concurrency: int, base: dict, limit: int
                        ) -> dict[str, int]:
    target = answers_name(corpus, f"{arm}{REREDUCE_SUFFIX}", repeat)
    done = {r["id"] for r in read_rows(SLUG, target) if not r.get("error")}
    rows = [r for r in read_rows(SLUG, answers_name(corpus, arm, repeat))
            if not r.get("error") and r["id"] not in done]
    rows = rows[:limit] if limit else rows
    name = f"{arm}{REREDUCE_SUFFIX}"
    contexts = ContextStore(raw_path(SLUG, f"contexts__{corpus}"))
    copies = [r for r in rows if stored_tokens(r) <= REDUCE_SENSITIVITY]
    for row in copies:
        append_row(SLUG, target, row | {"arm": name, "usd": 0.0, "calls": [],
                                        "copied": True} | base)

    async def work(row: dict) -> dict:
        q = qs[row["id"]]
        start = time.perf_counter()
        reply, calls, trace = await arms.rereduce(q["question"], row["trace"]["points"],
                                                  REDUCE_SENSITIVITY)
        outcome = Outcome(reply, contexts=[], docs=row.get("docs") or [], calls=calls,
                          trace=row["trace"] | trace | {"source_repeat": repeat})
        return answer_row(q, name, repeat, corpus, outcome, time.perf_counter() - start,
                          contexts) | {"set": row.get("set"), "copied": False} | base

    def failed(row: dict, error: BaseException, calls: list[Call]) -> dict:
        q = qs[row["id"]]
        made = error_row(q, name, repeat, corpus, error, calls)
        return made | {"rejected": paid.is_rejected(made["error"]), "scope": q["scope"],
                       "family": q["family"], "kind": q["kind"]} | base

    redo = [r for r in rows if stored_tokens(r) > REDUCE_SENSITIVITY]
    counts = await paid.run_units(redo, work, failed, lambda row: append_row(SLUG, target, row),
                                  budget, Estimate(first_estimate(list(qs.values()))),
                                  concurrency)
    return counts | {"copied": len(copies), "already": len(done)}


async def main_async(args: argparse.Namespace) -> dict[str, int]:
    every = questions.load(args.corpus)
    base = run_base(limit=args.limit, reduce_cap=REDUCE_SENSITIVITY,
                    questions_sha=questions.questions_sha(every))
    budget = paid.stage_budget(args.corpus, args.max_usd)
    by_id = {q["id"]: q for q in every}
    skipped: dict[str, int] = {}
    for arm, repeat in sources(args.corpus):
        counts = await rereduce_file(args.corpus, arm, repeat, by_id, budget,
                                     args.concurrency, base, args.limit)
        if counts["skipped_budget"]:
            skipped[f"{arm}{REREDUCE_SUFFIX}"] = counts["skipped_budget"]
        print(f"{arm}{REREDUCE_SUFFIX} r{repeat} {counts} spent=${budget.spent:.4f}",
              flush=True)
    return skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--limit", type=int, default=0, help="the first N rows of each file")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--max-usd", type=float, required=True,
                        help="the stage cap, counted over every paid file of the corpus")
    args = parser.parse_args()
    paid.refuse_uncommitted()
    paid.require_keys(paid.GENERATOR_KEY)
    skipped = asyncio.run(main_async(args))
    if skipped:
        print(paid.stopped_line(skipped, args.max_usd), flush=True)
        raise SystemExit(paid.BUDGET_STOP)


if __name__ == "__main__":
    main()


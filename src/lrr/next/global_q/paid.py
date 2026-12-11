"""What every paid step of global_q shares: the stage budget, the key check, and one
loop that spends under it.

`lrr.run_generation.run_arm` cannot be reused, because it writes under
results/raw/generation; `run_units` is its loop over any unit of paid work (a
question, a community to summarise, a row to re-reduce), with the money handled by
`lrr.budget` exactly as there: a unit starts only when its reservation fits beside the
spend recorded and the reservations in flight; it settles at its real cost, also when
it fails; a unit cancelled after it paid writes an `interrupted` row so the next
invocation's cap counts the spend; and the first unit can run alone so the rest read a
prompt cache instead of writing it.

The stage budget counts every paid file of the corpus (preflight, summaries, answers,
judge), so the steps of a stage share one cap and a rerun cannot spend it twice.

Every paid command first calls `refuse_uncommitted`: rows bound for the repository's
results must come from committed code, and `append_row` would refuse the first row only
after its call had been paid, losing that row and its spend.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict

from lrr.budget import Budget, Estimate, cap_text, open_budget
from lrr.keys import api_key
from lrr.llm import Call, recording
from lrr.next import common
from lrr.next.common import raw_names, raw_path
from lrr.next.global_q.settings import REJECTED_MARKERS, SLUG
from lrr.run_generation import BUDGET_STOP, stopped_line

__all__ = ["BUDGET_STOP", "run_units", "stage_budget", "stopped_line", "stopped_units"]

PAID_KINDS = ("preflight", "summaries", "answers", "judge")
GENERATOR_KEY = "ANTHROPIC_API_KEY"
JUDGE_KEY = "OPENAI_API_KEY"
PROBE = "answers__probe"  # a raw file name in the folder every paid row goes to


def refuse_uncommitted() -> dict:
    """Refuse uncommitted code before a paid command reads a key or makes a call, when
    its rows would go to the repository's results (a trial folder takes anything).
    Returns the code version that was checked."""
    base = common.run_base()
    common.refuse_dirty(SLUG, [base], common.raw_path(SLUG, PROBE))
    return {"code": base["code"], "commit": base["commit"]}


def paid_names(corpus: str) -> list[str]:
    """The follow-up's raw files that record spend on this corpus."""
    return [name for name in raw_names(SLUG)
            if name.split("__")[0] in PAID_KINDS and name.split("__")[1:2] == [corpus]]


def stage_budget(corpus: str, cap: float) -> Budget:
    return open_budget(cap, [raw_path(SLUG, name) for name in paid_names(corpus)])


def require_keys(*names: str) -> None:
    """Fail before any work when a key is missing, with lrr.keys' own message. The
    values are read and dropped, never printed."""
    for name in names:
        api_key(name)


def stopped_units(skipped: dict[str, int], cap: float, what: str) -> str:
    """The one line a step stopped at its cap ends with, for units that are not answers
    (`stopped_line` words it for answers)."""
    parts = ", ".join(f"{name} {count}" for name, count in skipped.items())
    return (f"Stopped at the spend cap of {cap_text(cap)}: {sum(skipped.values())} {what} "
            f"not started. Skipped: {parts}. Run the same command again with a higher "
            "--max-usd to resume; finished work is not paid for again.")


def is_rejected(error: str) -> bool:
    """A refusal by the provider (rate limit, prompt too long), not a wrong answer."""
    return any(marker in error for marker in REJECTED_MARKERS)


def failure(error: BaseException, calls: list[Call]) -> dict:
    """The fields of a failed unit: the error, whether the provider refused it, and the
    calls it paid for before it failed."""
    message = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
    return {"error": message[:500], "rejected": is_rejected(message),
            "calls": [asdict(c) for c in calls], "usd": sum(c.usd for c in calls)}


async def run_units[T](units: Sequence[T], work: Callable[[T], Awaitable[dict]],
                       failed: Callable[[T, BaseException, list[Call]], dict],
                       write: Callable[[dict], object], budget: Budget, estimate: Estimate,
                       concurrency: int, first_alone: bool = False) -> dict[str, int]:
    """Run `work` on every unit under the budget; `write` each row as it finishes.
    `failed` builds the row of a unit that raised, with the `usd` it paid (it gets
    `interrupted: True` added when the unit was cancelled from outside, and is written
    then only if it paid). Returns the counts."""
    gate = asyncio.Semaphore(concurrency)
    counts = {"ran": 0, "errors": 0, "rejected": 0, "skipped_budget": 0}

    async def one(unit: T) -> None:
        async with gate:
            token = await budget.reserve(estimate.amount())
            if token is None:
                counts["skipped_budget"] += 1
                return
            with recording() as calls:
                try:
                    row = await work(unit)
                    counts["ran"] += 1
                except Exception as error:  # noqa: BLE001 - recorded in the row and counted
                    row = failed(unit, error, list(calls))
                    counts["errors"] += 1
                    counts["rejected"] += bool(row.get("rejected"))
                except BaseException as stop:  # cancelled: record what was paid, then stop
                    row = failed(unit, stop, list(calls)) | {"interrupted": True}
                    budget.settle(token, row["usd"])
                    if row["usd"] or calls:  # synchronous, so it completes while cancelling
                        write(row)
                    raise
            budget.settle(token, row["usd"])
            estimate.observe(row["usd"])
            write(row)

    todo = list(units)
    if first_alone and todo:
        await one(todo[0])
        todo = todo[1:]
    await asyncio.gather(*(one(unit) for unit in todo))
    return counts

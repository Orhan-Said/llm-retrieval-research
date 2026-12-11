"""One paid stage of global_q: every paid step of one corpus, in order, under one cap.

    python -m lrr.next.global_q.stage --corpus vault-S --max-usd 4.00
    python -m lrr.next.global_q.stage --corpus vault-L --max-usd 8.00

The two corpora are separate commands (there is no --all), so the vault-S results can
be read before vault-L is paid for. Every step opens its budget over all of the
corpus's paid files (`paid.stage_budget`), so the steps share the one cap and a rerun
resumes without paying twice. The steps:

1. The no-LLM prerequisites if their files are missing (questions, communities).
2. Preflight: one cheap call recording the rate-limit headers; sets the concurrency.
3. Summary set 0 of C1 and C0 at 600 tokens.
4. vault-S only: the pilot, the first PILOT_QUESTIONS of RUN_ORDER on repeat 0 for the
   six primary arms, then `pilot_check`: the spend so far plus each arm's measured mean
   per answer times the answers left plus the quoted builds left must fit the cap.
5. The remaining summary sets (vault-S: sets 1 and 2; the t300 and t1200 sets).
6. The six primary arms, all repeats.
7. vault-S only: the length variants, repeat 0.
8. The re-reduce at 8,000 tokens of points.
9. The judge on the theme rows of repeat 0.

A step that stops at the cap ends the command with exit status 3 and one line; the
summary is a separate command (`python -m lrr.next.global_q.summary`). Without
ANTHROPIC_API_KEY or OPENAI_API_KEY the stage fails before any work.
"""

from __future__ import annotations

import argparse
import asyncio

from lrr.corpus import load_documents
from lrr.llm import GENERATOR
from lrr.next.common import raw_names, read_rows, run_base, write_rows
from lrr.next.global_q import (
    communities,
    costs,
    judge,
    paid,
    preflight,
    questions,
    rereduce,
    run,
    summaries,
)
from lrr.next.global_q.settings import (
    JUDGE,
    PILOT_QUESTIONS,
    PRIMARY_ARMS,
    REPEATS,
    RUN_ORDER,
    SLUG,
    STAGE_CAPS,
    SUMMARY_SETS,
    SUMMARY_TARGET,
    SWEEP_ARMS,
    SWEEP_TARGETS,
)
from lrr.prices import check_independent

Build = tuple[str, int, int]  # level, target, set
BUILD_ORDER = ("C1", "C0")  # the primary level first: a stop at the cap cuts the variant


def first_builds() -> list[Build]:
    return [(level, SUMMARY_TARGET, 0) for level in BUILD_ORDER]


def later_builds(corpus: str) -> list[Build]:
    sets = SUMMARY_SETS[corpus]
    out = [(level, SUMMARY_TARGET, s) for s in range(1, sets) for level in BUILD_ORDER]
    if corpus == "vault-S":
        out += [("C1", target, 0) for target in SWEEP_TARGETS]
    return out


def answers_left(corpus: str, arm: str, repeats: int, n: int) -> int:
    done = sum(len({r["id"] for r in read_rows(SLUG, run.answers_name(corpus, arm, r))
                    if not r.get("error")}) for r in range(repeats))
    return repeats * n - done


def measured_mean(corpus: str, arm: str) -> float | None:
    rows = [r for r in read_rows(SLUG, run.answers_name(corpus, arm, 0)) if not r.get("error")]
    return sum(r["usd"] for r in rows) / len(rows) if rows else None


def builds_left(corpus: str, builds: list[Build]) -> float:
    """The typical quote of the communities not yet summarised in these sets."""
    sizes = costs.level_sizes(corpus)
    total = 0.0
    for level, target, set_no in builds:
        done = summaries.good_rows(corpus, level, target, set_no)
        left = [size for i, size in enumerate(sizes[level]) if i not in done]
        total += costs.build_quote(left, costs.TYPICAL_OUTPUT, target)
    return total


def projection(spent: float, means: dict[str, float], left: dict[str, int],
               builds: float) -> float:
    """Spend so far, plus each arm's mean per answer times its answers left, plus the
    builds left."""
    return spent + sum(means[arm] * left[arm] for arm in left) + builds


def pilot_check(corpus: str, cap: float, n: int) -> dict:
    """The projected stage total after the pilot. A length variant is priced at the
    measured mean of the primary community arm, which it equals but for the length."""
    spent = paid.stage_budget(corpus, cap).spent
    means = {arm: measured_mean(corpus, arm) for arm in PRIMARY_ARMS}
    missing = [arm for arm, mean in means.items() if mean is None]
    if missing:
        raise ValueError(f"the pilot left no answer of {', '.join(missing)}")
    priced = {arm: float(mean) for arm, mean in means.items() if mean is not None}
    left = {arm: answers_left(corpus, arm, REPEATS[corpus], n) for arm in PRIMARY_ARMS}
    for arm in SWEEP_ARMS:
        priced[arm] = priced["gq_community_c1_t600"]
        left[arm] = answers_left(corpus, arm, 1, n)
    total = projection(spent, priced, left, builds_left(corpus, later_builds(corpus)))
    return {"corpus": corpus, "spent": spent, "projected": total, "cap": cap,
            "fits": total <= cap, "means": priced, "left": left}


def answers_args(corpus: str, cap: float, arms: tuple[str, ...], repeats: int,
                 ids: list[str] | None, concurrency: int) -> argparse.Namespace:
    return argparse.Namespace(corpus=corpus, arms=list(arms), repeats=repeats, limit=0, ids=ids,
                           concurrency=concurrency, max_usd=cap)


def prerequisites(corpus: str) -> None:
    if f"questions__{corpus}" not in raw_names(SLUG):
        questions.write(corpus)
    if communities.name_of(corpus) not in raw_names(SLUG):
        rows = [row | run_base(corpus=corpus) for row in communities.build(corpus)]
        write_rows(SLUG, communities.name_of(corpus), rows)
    print(f"stage {corpus}: questions and communities in place", flush=True)


async def build(corpus: str, cap: float, sets: list[Build], concurrency: int
                ) -> dict[str, int]:
    docs = load_documents(corpus)
    budget = paid.stage_budget(corpus, cap)
    skipped = {}
    for level, target, set_no in sets:
        counts = await summaries.build_set(corpus, docs, level, target, set_no, budget,
                                           concurrency, run_base())
        label = summaries.summaries_name(corpus, level, target, set_no)
        print(f"{label} {counts} spent=${budget.spent:.4f}", flush=True)
        if counts["skipped_budget"]:
            skipped[label] = counts["skipped_budget"]
    return skipped


def stop(skipped: dict[str, int], cap: float, what: str) -> None:
    if skipped:
        print(paid.stopped_units(skipped, cap, what), flush=True)
        raise SystemExit(paid.BUDGET_STOP)


async def stage(corpus: str, cap: float) -> None:
    prerequisites(corpus)
    counts = await preflight.preflight(corpus, cap)
    stop({"preflight": counts["skipped_budget"]} if counts["skipped_budget"] else {}, cap,
         "calls")
    if counts["errors"]:
        raise SystemExit(f"stage {corpus}: the preflight call failed; see preflight__{corpus}")
    concurrency = preflight.concurrency_for(corpus)
    print(f"stage {corpus}: concurrency {concurrency}", flush=True)
    stop(await build(corpus, cap, first_builds(), concurrency), cap, "summaries")
    bench = run.build_bench(corpus)
    n = len(questions.load(corpus))
    if corpus == "vault-S":
        pilot = answers_args(corpus, cap, PRIMARY_ARMS, 1, list(RUN_ORDER[:PILOT_QUESTIONS]),
                             concurrency)
        stop(await run.run_all(bench, pilot), cap, "answers")
        check = pilot_check(corpus, cap, n)
        print(f"pilot: spent ${check['spent']:.4f}, projected ${check['projected']:.4f} "
              f"of ${cap:.2f}", flush=True)
        if not check["fits"]:
            print("Stopped after the pilot: the projected stage total is above the cap.",
                  flush=True)
            raise SystemExit(paid.BUDGET_STOP)
    stop(await build(corpus, cap, later_builds(corpus), concurrency), cap, "summaries")
    primary = answers_args(corpus, cap, PRIMARY_ARMS, REPEATS[corpus], None, concurrency)
    stop(await run.run_all(bench, primary), cap, "answers")
    if corpus == "vault-S":
        variants = answers_args(corpus, cap, SWEEP_ARMS, 1, None, concurrency)
        stop(await run.run_all(bench, variants), cap, "answers")
    again = argparse.Namespace(corpus=corpus, limit=0, concurrency=concurrency, max_usd=cap)
    stop(await rereduce.main_async(again), cap, "answers")
    stop(await judge.judge_rows(corpus, list(run.ARMS), paid.stage_budget(corpus, cap)), cap,
         "grades")
    print(f"stage {corpus}: done, spent ${paid.stage_budget(corpus, cap).spent:.4f}",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, choices=list(STAGE_CAPS))
    parser.add_argument("--max-usd", type=float, required=True,
                        help=f"the stage cap (planned: {STAGE_CAPS})")
    args = parser.parse_args()
    paid.refuse_uncommitted()
    check_independent(GENERATOR, JUDGE)
    paid.require_keys(paid.GENERATOR_KEY, paid.JUDGE_KEY)
    asyncio.run(stage(args.corpus, args.max_usd))


if __name__ == "__main__":
    main()

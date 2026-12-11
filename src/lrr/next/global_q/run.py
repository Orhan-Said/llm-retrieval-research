"""The paid answer runner of global_q: every arm on the global questions of one corpus.

    python -m lrr.next.global_q.run --corpus vault-S --arms gq_rag_ref long_context \\
        --repeats 3 --max-usd 4.00

Rows go to `answers__<corpus>__<arm>__r<repeat>` in the follow-up's raw folder, one per
question, scored with `scoring.score_global` (and under every matcher mode, `sweep`).
Questions run in RUN_ORDER; `--limit N` takes the first N, so a trial or the pilot is
a mixed slice. A rerun skips every question that has a row without an error, so a run
stopped at the cap resumes without paying twice; a question cancelled after it paid
leaves an `interrupted` row. A question the provider refused (rate limit, prompt too
long) leaves an error row marked `rejected`, which the summary keeps apart from wrong
answers. `long_context` asks its first question alone, so the rest read the cache.

`--max-usd` is required: it is the stage cap, counted over every paid file of the
corpus (`paid.stage_budget`). A run stopped at the cap with questions left prints one
line and exits with status 3. A run without ANTHROPIC_API_KEY fails before any work.
On vault-S, repeat b of the primary community arms reads summary set b.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import asdict

from lrr import estimates
from lrr.arms import simple
from lrr.arms.base import Arm, Bench, Outcome
from lrr.budget import Budget, Estimate
from lrr.corpus import load_documents
from lrr.estimates import question_cost
from lrr.llm import TRUNCATED, Call
from lrr.next.common import append_row, raw_path, read_rows, run_base
from lrr.next.global_q import arms, communities, costs, paid, preflight, questions
from lrr.next.global_q.scoring import score_global, sweep
from lrr.next.global_q.settings import (
    BM25_MR,
    CHUNK,
    EMBEDDER,
    LONG,
    PRIMARY_ARMS,
    RAG_REF,
    REPEATS,
    SLUG,
    SOURCE_MR,
    SUMMARY_SETS,
    SUMMARY_TARGET,
    SWEEP_ARMS,
)
from lrr.next.global_q.summaries import community_text, load_set
from lrr.prompts import parse_answer
from lrr.retrieval import methods
from lrr.retrieval.index import build_index
from lrr.run_generation import error_row
from lrr.store import ContextStore

ARMS = (*PRIMARY_ARMS, *SWEEP_ARMS)


def answers_name(corpus: str, arm: str, repeat: int) -> str:
    return f"answers__{corpus}__{arm}__r{repeat}"


def community_of(arm: str) -> tuple[str, int] | None:
    """(level, target) of a community arm, as in gq_community_c1_t600; else None."""
    if not arm.startswith("gq_community_"):
        return None
    level, target = arm.removeprefix("gq_community_").split("_t")
    return level.upper(), int(target)


def summary_set(corpus: str, arm: str, repeat: int) -> int:
    """The summary set an arm reads in a repeat: set b in repeat b for the primary target
    (vault-S builds three), set 0 for the length variants, which run repeat 0 only."""
    found = community_of(arm)
    if found is None:
        raise ValueError(f"{arm} reads no summaries")
    sets = SUMMARY_SETS.get(corpus, 1) if found[1] == SUMMARY_TARGET else 1
    if repeat >= sets:
        raise ValueError(f"{arm} on {corpus}: no summary set for repeat {repeat} "
                         f"({sets} built)")
    return repeat


def source_texts(corpus: str) -> list[str]:
    """The C1 communities' raw text, laid out as the summaries' input is."""
    docs = load_documents(corpus)
    return [community_text(docs, members) for members in communities.load(corpus, "C1")]


def open_arm(name: str, corpus: str, repeat: int) -> tuple[Arm, int | None]:
    """The arm for one repeat, and the summary set it reads (None if it reads none)."""
    if name == RAG_REF:
        return simple.rag(methods.make_graph_expand(backlinks=True)), None
    if name == LONG:
        return simple.long_context, None
    if name == BM25_MR:
        return arms.make_bm25_arm(arms.bm25_batches(corpus)), None
    if name == SOURCE_MR:
        return arms.make_source_arm(source_texts(corpus), repeat,
                                    communities.stored_sha(corpus)), None
    found = community_of(name)
    if found is None:
        raise ValueError(f"unknown arm {name!r}; known: {', '.join(ARMS)}")
    set_no = summary_set(corpus, name, repeat)
    return arms.make_community_arm(load_set(corpus, *found, set_no), repeat), set_no


def first_estimate(name: str, bench: Bench, qs: list[dict]) -> float:
    """The first reservation: lrr.estimates for the two existing arms, and every call at
    MAX_TOKENS of output for the new ones (the rule of lrr.estimates)."""
    if name == LONG:
        return estimates.first_estimate("long_context", bench, qs)
    if name == RAG_REF:
        return estimates.first_estimate("graph_expand", bench, qs)
    corpus = bench.index.corpus
    sizes = costs.level_sizes(corpus)
    return question_cost(costs.arm_prompts(name, bench, qs, sizes, REPEATS.get(corpus, 1)))


def usage(calls: list[Call]) -> dict:
    return {"prompt_tokens": sum(c.fresh_input + c.cache_read + c.cache_write for c in calls),
            "output_tokens": sum(c.output for c in calls),
            "cache_read": sum(c.cache_read for c in calls),
            "cache_write": sum(c.cache_write for c in calls)}


def answer_row(q: dict, arm: str, repeat: int, corpus: str, outcome: Outcome, seconds: float,
               contexts: ContextStore) -> dict:
    answer = parse_answer(outcome.reply)
    return {"corpus": corpus, "arm": arm, "repeat": repeat, "id": q["id"],
            "scope": q["scope"], "family": q["family"], "kind": q["kind"],
            "type": q["type"], "subtype": q["subtype"], "answer_kind": q["answer_kind"],
            "vocab": q["vocab"], "truth": q["answer"], "reply": outcome.reply,
            "answer": answer, "parsed": answer is not None, **score_global(answer, q),
            "sweep": sweep(answer, q), "calls": [asdict(c) for c in outcome.calls],
            "usd": sum(c.usd for c in outcome.calls), **usage(outcome.calls),
            "stop_reason": outcome.calls[-1].stop_reason if outcome.calls else "",
            "truncated": any(c.stop_reason == TRUNCATED for c in outcome.calls),
            "llm_s": round(sum(c.seconds for c in outcome.calls), 4),
            "retrieval_s": round(outcome.retrieval_s, 4), "total_s": round(seconds, 4),
            "docs": outcome.docs, "context_ids": [contexts.put(c) for c in outcome.contexts],
            "trace": outcome.trace}


async def run_arm(bench: Bench, name: str, arm: Arm, qs: list[dict], repeat: int,
                  contexts: ContextStore, budget: Budget, concurrency: int,
                  estimate: Estimate, base: dict) -> dict[str, int]:
    """Ask `qs` in order; every row carries `base` (run_base, the set, questions_sha)."""
    corpus = bench.index.corpus
    name_of_file = answers_name(corpus, name, repeat)
    done = {r["id"] for r in read_rows(SLUG, name_of_file) if not r.get("error")}
    todo = [q for q in qs if q["id"] not in done]

    async def work(q: dict) -> dict:
        start = time.perf_counter()
        outcome = await arm(bench, q)
        return answer_row(q, name, repeat, corpus, outcome, time.perf_counter() - start,
                          contexts) | base

    def failed(q: dict, error: BaseException, calls: list[Call]) -> dict:
        row = error_row(q, name, repeat, corpus, error, calls)
        return row | {"rejected": paid.is_rejected(row["error"]), "scope": q["scope"],
                      "family": q["family"], "kind": q["kind"]} | base

    counts = await paid.run_units(todo, work, failed,
                                  lambda row: append_row(SLUG, name_of_file, row), budget,
                                  estimate, concurrency, first_alone=name == LONG)
    return counts | {"already": len(done)}


def pick(qs: list[dict], limit: int, ids: list[str] | None) -> list[dict]:
    """`ids` if given, else the first `limit` of RUN_ORDER (the file order), else all."""
    if ids:
        return [q for q in qs if q["id"] in set(ids)]
    return qs[:limit] if limit else qs


def repeats_of(name: str, repeats: int) -> int:
    """The length variants run repeat 0 only."""
    return 1 if name in SWEEP_ARMS else repeats


async def run_all(bench: Bench, args: argparse.Namespace) -> dict[str, int]:
    """Runs every arm; returns how many answers of each arm the cap kept from starting."""
    corpus = bench.index.corpus
    every = questions.load(corpus)
    qs = pick(every, args.limit, args.ids)
    sha = questions.questions_sha(every)
    contexts = ContextStore(raw_path(SLUG, f"contexts__{corpus}"))
    budget = paid.stage_budget(corpus, args.max_usd)
    base = run_base(limit=args.limit, ids=sorted(args.ids or []), questions_sha=sha)
    skipped: dict[str, int] = {}
    for name in args.arms:
        repeats = repeats_of(name, args.repeats)
        append_row(SLUG, "plans", {"corpus": corpus, "arm": name, "repeats": repeats} | base)
        estimate = Estimate(first_estimate(name, bench, qs))
        for repeat in range(repeats):
            arm, set_no = open_arm(name, corpus, repeat)
            counts = await run_arm(bench, name, arm, qs, repeat, contexts, budget,
                                   args.concurrency, estimate, base | {"set": set_no})
            if counts["skipped_budget"]:
                skipped[name] = skipped.get(name, 0) + counts["skipped_budget"]
            print(f"{name:22} r{repeat} {counts} spent=${budget.spent:.4f}", flush=True)
    return skipped


def build_bench(corpus: str) -> Bench:
    return Bench(build_index(corpus, *CHUNK, EMBEDDER))


async def main_async(args: argparse.Namespace) -> dict[str, int]:
    """Runs the arms with the defaults filled into a copy of `args`: the repeats of the
    corpus and the concurrency of its preflight row."""
    paid.require_keys(paid.GENERATOR_KEY)
    filled = argparse.Namespace(**vars(args) | {
        "repeats": REPEATS.get(args.corpus, 1) if args.repeats is None else args.repeats,
        "concurrency": (preflight.concurrency_for(args.corpus) if args.concurrency is None
                        else args.concurrency)})
    return await run_all(build_bench(args.corpus), filled)


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("--corpus", required=True)
    out.add_argument("--arms", nargs="+", default=list(PRIMARY_ARMS))
    out.add_argument("--repeats", type=int, default=None,
                     help="repeats 0 to N-1 (default: 3 on vault-S, 1 on vault-L)")
    out.add_argument("--limit", type=int, default=0, help="the first N questions of RUN_ORDER")
    out.add_argument("--ids", nargs="*", help="only these question ids")
    out.add_argument("--concurrency", type=int, default=None,
                     help="questions in flight (default: from the preflight row)")
    out.add_argument("--max-usd", type=float, required=True,
                     help="the stage cap, counted over every paid file of the corpus")
    return out


def main() -> None:
    args = parser().parse_args()
    paid.refuse_uncommitted()
    paid.require_keys(paid.GENERATOR_KEY)
    skipped = asyncio.run(main_async(args))
    if skipped:  # a non-zero exit, so a script stops before it summarises a partial run
        print(paid.stopped_line(skipped, args.max_usd), flush=True)
        raise SystemExit(paid.BUDGET_STOP)


if __name__ == "__main__":
    main()

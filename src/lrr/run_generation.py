"""Run generation arms: retrieve (or not), let the generator answer, score the answer.

    python -m lrr.run_generation --corpus vault-S --arms bm25 hybrid --repeats 3

Questions start in the balanced order of lrr.sampling (turns over the types and
their families), so a stop at the spend cap leaves a balanced slice rather than
cutting the last types of the file. Rows are appended as they finish, in whatever
order they finish; no reader depends on that order. Every row records the run's
`limit` (and `ids`), from which lrr.summary_generation works out which questions
were planned, and the `commit` and `code` it ran (lrr.retrieval.provenance). Each
arm an invocation opens also adds that plan, with its repeats, to plans_path(), so
an arm or a repeat that the cap kept from writing any row still shows as planned
and incomplete.

A rerun skips every question that already has a row without an error, so an
interrupted or budget-stopped run can be resumed without paying twice for a
finished question. A question cancelled after it paid for calls (Ctrl-C) leaves
an error row marked `interrupted`, so its spend counts against the next
invocation's cap and the question is tried again.

`--max-usd` caps the spend recorded in the output files of the arms and repeats
named, across invocations: a run starts from the usd already written in those
files (failed rows included, since a failed question still pays for the calls
it made). A question starts only when the spend so far, the reservations of the
questions in flight and its own reservation fit under the cap; its reservation
is the larger of the arm's first estimate (lrr.estimates) and the most a
question of that arm has cost in this run. A question that costs more than it
reserved can still take the total past the cap, by at most that excess for each
question in flight. A run that stopped at the cap with questions left prints one
line saying how many of which arms, and exits with status 3, so a script stops
before it writes summaries.

Retrieval is scored with rank metrics (recall@k, MRR, nDCG) only when the arm's
docs are a ranking. The agents' docs are every note they were shown, in the order
seen: their rows get `evidence_shown` (the share of evidence groups among all
notes shown), `notes_shown` and `tool_calls` instead, and `ranked` says which.

kg_rag refuses a knowledge graph that does not cover every chunk; --partial-graph
allows one for the pilot, and every row's trace then says so.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from lrr.arms import agentic, kg, simple, text2sql, vault_mcp
from lrr.arms.base import Arm, Bench, Outcome
from lrr.budget import Budget, Estimate, cap_text, open_budget
from lrr.corpus import ROOT, count_tokens, load_questions
from lrr.estimates import first_estimate
from lrr.llm import TRUNCATED, Call, recording
from lrr.metrics import complete_at_k, mrr, ndcg_at_k, recall_at_k, score_answer
from lrr.prompts import parse_answer
from lrr.retrieval import methods
from lrr.retrieval.index import build_index
from lrr.retrieval.provenance import versions
from lrr.sampling import balanced
from lrr.store import ContextStore, append_row, read_rows

OUT = ROOT / "results" / "raw" / "generation"
BUDGET_STOP = 3  # exit status of a run that stopped at its spend cap with questions left
CHUNK = (256, 32)
CHILD = (64, 16)


VAULT_ONLY = ("graph_expand", "graph_ppr", "agentic_search", "agentic_vault", "text2sql")


@asynccontextmanager
async def open_arm(name: str, bench: Bench, partial_graph: bool = False) -> AsyncIterator[Arm]:
    """Build one arm. A context manager because two arms start the MCP server."""
    index = bench.index
    if name in VAULT_ONLY and index.vault is None:
        raise ValueError(f"{name} needs a vault; {index.corpus} has no links or frontmatter")
    plain = {"closed_book": simple.closed_book, "long_context": simple.long_context,
             "hyde": simple.hyde, "multi_query": simple.multi_query}
    single = {"bm25": methods.bm25, "dense": methods.dense, "hybrid": methods.hybrid,
              "hybrid_rerank": methods.hybrid_rerank}
    if name in plain:
        yield plain[name]
    elif name in single:
        yield simple.rag(single[name])
    elif name == "parent_doc":
        children = build_index(index.corpus, *CHILD, index.embedder)
        yield simple.rag(methods.make_parent_doc(children))
    elif name == "graph_expand":
        yield simple.rag(methods.make_graph_expand(backlinks=True))
    elif name == "graph_ppr":
        yield simple.rag(methods.make_graph_ppr())
    elif name == "kg_rag":
        yield kg.make_kg_rag(index, allow_partial=partial_graph)
    elif name == "text2sql":
        assert index.vault is not None
        yield text2sql.make_text2sql(index.vault)
    elif name == "agentic_hybrid":
        yield agentic.make_agent(agentic.local_tools(bench))
    elif name in ("agentic_search", "agentic_vault"):
        assert index.vault is not None
        only = "search_notes,read_note" if name == "agentic_search" else ""
        async with vault_mcp.vault_server(str(index.vault.root), len(index.vault.notes),
                                          only) as tools:
            yield agentic.make_agent(tools)
    else:
        raise ValueError(f"unknown arm: {name}")


ARMS = ("closed_book", "long_context", "bm25", "dense", "hybrid", "hybrid_rerank", "parent_doc",
        "hyde", "multi_query", "graph_expand", "graph_ppr", "kg_rag", "agentic_search",
        "agentic_vault", "agentic_hybrid", "text2sql")


def to_row(q: dict, arm: str, repeat: int, corpus: str, outcome: Outcome, seconds: float,
           contexts: ContextStore) -> dict:
    answer = parse_answer(outcome.reply)
    scores = score_answer(answer or "", q["answer"], q["answer_kind"])
    row = {"corpus": corpus, "arm": arm, "repeat": repeat, "id": q["id"], "type": q["type"],
           "subtype": q["subtype"], "answer_kind": q["answer_kind"], "reply": outcome.reply,
           "answer": answer, "parsed": answer is not None, **scores,
           "docs": outcome.docs, "context_ids": [contexts.put(c) for c in outcome.contexts],
           "context_tokens": sum(count_tokens(c) for c in outcome.contexts),
           "calls": [asdict(c) for c in outcome.calls],
           "usd": sum(c.usd for c in outcome.calls),
           "stop_reason": outcome.calls[-1].stop_reason if outcome.calls else "",
           "truncated": any(c.stop_reason == TRUNCATED for c in outcome.calls),
           "llm_s": round(sum(c.seconds for c in outcome.calls), 4),
           "retrieval_s": round(outcome.retrieval_s, 4), "total_s": round(seconds, 4),
           "trace": outcome.trace, "ranked": outcome.ranked}
    return row | (rank_scores(q, outcome) if outcome.ranked else shown_scores(q, outcome))


def rank_scores(q: dict, outcome: Outcome) -> dict:
    """Rank metrics, for an arm whose docs are best first. An arm that retrieved
    nothing (closed book, long context) has nothing to score."""
    if not (q["evidence"] and outcome.docs):
        return {}
    return {"mrr": mrr(outcome.docs, q["evidence"]),
            **{f"recall@{k}": recall_at_k(outcome.docs, q["evidence"], k) for k in (5, 10)},
            "complete@5": complete_at_k(outcome.docs, q["evidence"], 5),
            "ndcg@10": ndcg_at_k(outcome.docs, q["evidence"], 10)}


def shown_scores(q: dict, outcome: Outcome) -> dict:
    """For an agent, whose docs are every note shown in the order seen: what share
    of the evidence it saw at all, and how much it looked at to get there. An agent
    that showed nothing found none of the evidence, so that counts as 0."""
    scores = {"notes_shown": len(outcome.docs), "tool_calls": outcome.trace.get("tool_calls", 0)}
    if q["evidence"]:
        scores["evidence_shown"] = recall_at_k(outcome.docs, q["evidence"], len(outcome.docs))
    return scores


def error_row(q: dict, arm: str, repeat: int, corpus: str, error: BaseException,
              calls: list[Call]) -> dict:
    """A failed question, with the calls it paid for before it failed, and its type,
    so the summary can count it as wrong in its group if it is never answered."""
    message = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
    return {"corpus": corpus, "arm": arm, "repeat": repeat, "id": q["id"], "type": q["type"],
            "subtype": q["subtype"], "answer_kind": q["answer_kind"], "error": message[:500],
            "calls": [asdict(c) for c in calls], "usd": sum(c.usd for c in calls)}


def interrupted_row(q: dict, arm: str, repeat: int, corpus: str, error: BaseException,
                    calls: list[Call]) -> dict:
    """A question stopped from outside (Ctrl-C, cancellation) after it paid for calls.
    Written so the next invocation's cap counts that spend; marked, so the summary
    does not count an interruption as the arm's wrong answer."""
    return error_row(q, arm, repeat, corpus, error, calls) | {"interrupted": True}


def output_path(corpus: str, arm: str, repeat: int) -> Path:
    return OUT / f"{corpus}__{arm}__r{repeat}.jsonl"


def plans_path() -> Path:
    """One line per arm an invocation opened: what it was meant to ask. Kept apart
    from the row files, whose readers expect a question per row."""
    return OUT / "plans" / "invocations.jsonl"


def output_paths(corpus: str, arms: list[str], repeats: int) -> list[Path]:
    """The files whose recorded spend counts against this invocation's cap."""
    return [output_path(corpus, arm, r) for arm in arms for r in range(repeats)]


async def run_arm(bench: Bench, name: str, arm: Arm, questions: list[dict], repeat: int,
                  contexts: ContextStore, budget: Budget, concurrency: int,
                  estimate: Estimate, stamp: dict | None = None) -> dict:
    """Ask `questions` in the order given. Every row written, failed and interrupted
    ones too, carries `stamp` (run_stamp)."""
    corpus = bench.index.corpus
    stamp = stamp or {}
    path = output_path(corpus, name, repeat)
    done = {r["id"] for r in read_rows(path) if not r.get("error")}
    todo = [q for q in questions if q["id"] not in done]
    gate = asyncio.Semaphore(concurrency)
    counts = {"ran": 0, "errors": 0, "skipped_budget": 0, "already": len(done)}

    async def attempt(q: dict, calls: list[Call]) -> dict:
        """The question's row: scored, or the error with the calls paid before it."""
        start = time.perf_counter()
        try:
            outcome = await arm(bench, q)
        except Exception as error:  # noqa: BLE001 - recorded in the row and counted
            counts["errors"] += 1
            return error_row(q, name, repeat, corpus, error, calls)
        counts["ran"] += 1
        return to_row(q, name, repeat, corpus, outcome, time.perf_counter() - start, contexts)

    async def one(q: dict) -> None:
        async with gate:
            token = await budget.reserve(estimate.amount())
            if token is None:
                counts["skipped_budget"] += 1
                return
            with recording() as calls:
                try:
                    row = await attempt(q, calls)
                except BaseException as stop:  # cancelled: record what was paid, then stop
                    budget.settle(token, sum(c.usd for c in calls))
                    if calls:  # append_row is synchronous, so it completes while cancelling
                        append_row(path, interrupted_row(q, name, repeat, corpus, stop, calls)
                                   | stamp)
                    raise
            budget.settle(token, row["usd"])
            estimate.observe(row["usd"])
            append_row(path, row | stamp)

    if name == "long_context" and todo:
        await one(todo[0])  # alone first, so the rest read the cache instead of writing it
        todo = todo[1:]
    await asyncio.gather(*(one(q) for q in todo))
    return counts


def pick_questions(corpus: str, limit: int, ids: list[str] | None) -> list[dict]:
    """`ids` if given; else the `limit` sample (lrr.sampling.stratified); else all.
    In the balanced order of lrr.sampling, so that a stop at the spend cap leaves
    every type and family a fair share instead of cutting the last types of the file."""
    order = balanced(load_questions(corpus))
    if ids:
        return [q for q in order if q["id"] in set(ids)]
    return order[:limit] if limit else order


def run_stamp(args: argparse.Namespace) -> dict:
    """What every row of an invocation records: the questions it was meant to ask
    (`limit`, and `ids` when given, which lrr.summary_generation turns back into
    the planned set with lrr.sampling) and the code that ran (`commit`, `code`)."""
    plan = {"limit": args.limit} | ({"ids": sorted(args.ids)} if args.ids else {})
    return plan | versions()


async def main_async(args: argparse.Namespace) -> dict[str, int]:
    """Runs every arm; returns how many questions of each arm the cap kept from starting."""
    bench = Bench(build_index(args.corpus, *CHUNK, args.embedder))
    questions = pick_questions(args.corpus, args.limit, args.ids)
    contexts = ContextStore(OUT / f"contexts__{args.corpus}.jsonl")
    budget = open_budget(args.max_usd, output_paths(args.corpus, args.arms, args.repeats))
    stamp = run_stamp(args)
    skipped: dict[str, int] = {}
    for name in args.arms:
        async with open_arm(name, bench, args.partial_graph) as arm:
            append_row(plans_path(), {"corpus": args.corpus, "arm": name,
                                      "repeats": args.repeats} | stamp)
            estimate = Estimate(first_estimate(name, bench, questions))
            for repeat in range(args.repeats):
                counts = await run_arm(bench, name, arm, questions, repeat, contexts, budget,
                                       args.concurrency, estimate, stamp)
                if counts["skipped_budget"]:
                    skipped[name] = skipped.get(name, 0) + counts["skipped_budget"]
                rows = [r for r in read_rows(output_path(args.corpus, name, repeat))
                        if not r.get("error")]
                em = sum(r["em"] for r in rows) / max(len(rows), 1)
                print(f"{name:16} r{repeat} {counts} em={em:.3f} "
                      f"spent=${budget.spent:.4f}", flush=True)
    if skipped:
        print(stopped_line(skipped, args.max_usd), flush=True)
    return skipped


def stopped_line(skipped: dict[str, int], cap: float) -> str:
    """The one line a run stopped at its cap ends with: how many answers of which
    arms. The counts are answers, so a question skipped in two repeats counts twice."""
    arms = ", ".join(f"{name} {count}" for name, count in skipped.items())
    total = sum(skipped.values())
    return (f"Stopped at the spend cap of {cap_text(cap)}: {total} answer{'s' * (total != 1)} "
            f"not started (one per question and repeat). Skipped: {arms}. Run the same "
            "command again with a higher --max-usd to resume; questions already answered "
            "are not paid for again.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="vault-S")
    parser.add_argument("--embedder", default="bge-base")
    parser.add_argument("--arms", nargs="+", required=True, choices=ARMS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0,
                        help="a fixed sample of N questions, stratified by type, family and "
                             "subtype (lrr.sampling); the same N on every run")
    parser.add_argument("--ids", nargs="*", help="only these question ids")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--partial-graph", action="store_true",
                        help="pilot only: let kg_rag run on a knowledge graph that does not "
                             "cover every chunk; every row's trace records the coverage")
    parser.add_argument("--max-usd", type=float, required=True,
                        help="cap on the usd recorded in the output files of these arms and "
                             "repeats, earlier runs and failed rows included; a question "
                             "starts only if its reservation fits, and one that costs more "
                             "than it reserved can pass the cap by that excess")
    args = parser.parse_args()
    skipped = asyncio.run(main_async(args))
    if skipped:  # a non-zero exit, so a script stops before it summarises a partial run
        raise SystemExit(BUDGET_STOP)


if __name__ == "__main__":
    main()

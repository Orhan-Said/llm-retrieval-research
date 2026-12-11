"""Community summary sets: build them under the stage budget, load them, and measure
how much of their members' facts they keep word for word.

    python -m lrr.next.global_q.summaries --corpus vault-S --levels C1 C0 --targets 600 \\
        --sets 0 --max-usd 4.00

One call per community over its member notes' full text (laid out with
`lrr.arms.simple.corpus_text`, members in title order), with the generic SUMMARY
prompt and a length target. Each set is one file,
`summaries__<corpus>__<level>__t<target>__s<set>`; a rerun summarises only the
communities with no good row yet. `load_set` refuses a set that misses a community or
was built on another partition, as `lrr.arms.kg` refuses a partial graph.

Verbatim retention needs no model: for each summary, the share of its member incidents'
root causes, detection methods and severities, and of its member decisions' chosen
options and rationales, that appear in the normalised summary text. It undercounts
paraphrased facts, hence the name.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from dataclasses import asdict

from lrr.arms.simple import corpus_text
from lrr.budget import Budget, Estimate
from lrr.corpus import count_tokens, load_documents
from lrr.llm import GENERATOR, MAX_TOKENS, Call, ask
from lrr.metrics import normalise
from lrr.next.common import append_row, read_rows, run_base, same_code
from lrr.next.global_q import communities, paid
from lrr.next.global_q.prompts import SUMMARY, summary_messages, words_for
from lrr.next.global_q.settings import LEVELS, SLUG, SUMMARY_SETS, SUMMARY_TARGET
from lrr.prices import cost
from lrr.vault.world import Division


def summaries_name(corpus: str, level: str, target: int, set_no: int) -> str:
    return f"summaries__{corpus}__{level}__t{target}__s{set_no}"


def summaries_sha(rows: list[dict]) -> str:
    plain = [[row["community"], row["summary"]] for row in rows]
    return hashlib.sha256(json.dumps(plain).encode()).hexdigest()


def good_rows(corpus: str, level: str, target: int, set_no: int) -> dict[int, dict]:
    """The last row without an error for each community."""
    rows = read_rows(SLUG, summaries_name(corpus, level, target, set_no))
    return {row["community"]: row for row in rows if not row.get("error")}


def load_set(corpus: str, level: str, target: int, set_no: int) -> list[dict]:
    """The summaries of one set in community order; refused unless every community of
    the stored partition has one, all were built on that partition, and all by one code
    version (a set resumed after a code change would mix two summary prompts)."""
    wanted = communities.load(corpus, level)
    sha = communities.stored_sha(corpus)
    found = good_rows(corpus, level, target, set_no)
    name = summaries_name(corpus, level, target, set_no)
    stale = sorted({row["partition_sha"] for row in found.values()} - {sha})
    if stale:
        raise ValueError(f"{name}: built on partition {stale[0][:12]}, not the stored "
                         f"partition {sha[:12]}")
    missing = [i for i in range(len(wanted)) if i not in found]
    if missing:
        raise ValueError(f"{name}: no summary of community {missing[0]} "
                         f"({len(missing)} of {len(wanted)} missing)")
    rows = [found[i] for i in range(len(wanted))]
    same_code(rows)
    return rows


def community_text(docs: dict[str, str], members: list[str]) -> str:
    return corpus_text({title: docs[title] for title in members})


def bound(text: str, target: int) -> float:
    """The most one summary call can cost: its prompt and a full MAX_TOKENS reply."""
    prompt = count_tokens(SUMMARY.format(words=words_for(target))) + count_tokens(text)
    return cost(GENERATOR, prompt, 0, 0, MAX_TOKENS)


async def build_set(corpus: str, docs: dict[str, str], level: str, target: int, set_no: int,
                    budget: Budget, concurrency: int, base: dict, limit: int = 0
                    ) -> dict[str, int]:
    """Summarise every community of the set that has no good row yet."""
    members = communities.load(corpus, level)
    sha = communities.stored_sha(corpus)
    done = good_rows(corpus, level, target, set_no)
    todo = [i for i in range(len(members)) if i not in done]
    todo = todo[:limit] if limit else todo
    name = summaries_name(corpus, level, target, set_no)
    texts = {i: community_text(docs, members[i]) for i in todo}
    head = {"corpus": corpus, "level": level, "target": target, "set": set_no,
            "partition_sha": sha}

    async def work(i: int) -> dict:
        reply, call = await ask(summary_messages(texts[i], target), "summary")
        return head | {"community": i, "members": members[i], "summary": reply,
                       "summary_tokens": count_tokens(reply), "call": asdict(call),
                       "usd": call.usd} | base

    def failed(i: int, error: BaseException, calls: list[Call]) -> dict:
        return head | {"community": i, "members": members[i]} | paid.failure(error, calls) | base

    estimate = Estimate(max((bound(texts[i], target) for i in todo), default=0.0))
    counts = await paid.run_units(todo, work, failed, lambda row: append_row(SLUG, name, row),
                                  budget, estimate, concurrency)
    return counts | {"already": len(done)}


def fact_lookup(world: list[Division]) -> dict[str, dict[str, str]]:
    """note title -> the facts retention looks for in it."""
    out: dict[str, dict[str, str]] = {}
    for div in world:
        for i in div.incidents:
            out[i.key] = {"root_cause": i.root_cause, "detection": i.detected_by,
                          "severity": f"SEV{i.severity}"}
        for d in div.decisions:
            out[d.key] = {"chosen": d.chosen, "rationale": d.rationale}
    return out


def member_facts(members: list[str], lookup: dict[str, dict[str, str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for title in members:
        for fact, value in lookup.get(title, {}).items():
            out.setdefault(fact, []).append(value)
    return out


def retained(summary: str, facts: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """Per fact with any values: how many appear word for word, and how many there are."""
    text = f" {normalise(summary)} "
    return {fact: (sum(f" {normalise(v)} " in text for v in values), len(values))
            for fact, values in facts.items() if values}


def retention(summary: str, facts: dict[str, list[str]]) -> dict[str, float]:
    return {fact: kept / n for fact, (kept, n) in retained(summary, facts).items()}


async def main_async(args: argparse.Namespace) -> dict[str, int]:
    paid.require_keys(paid.GENERATOR_KEY)
    docs = load_documents(args.corpus)
    budget = paid.stage_budget(args.corpus, args.max_usd)
    base = run_base(limit=args.limit)
    skipped: dict[str, int] = {}
    for set_no in args.sets:
        for target in args.targets:
            for level in args.levels:
                counts = await build_set(args.corpus, docs, level, target, set_no, budget,
                                         args.concurrency, base, args.limit)
                label = summaries_name(args.corpus, level, target, set_no)
                if counts["skipped_budget"]:
                    skipped[label] = counts["skipped_budget"]
                print(f"{label} {counts} spent=${budget.spent:.4f}", flush=True)
    return skipped


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("--corpus", required=True, choices=list(SUMMARY_SETS))
    out.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS)
    out.add_argument("--targets", nargs="+", type=int, default=[SUMMARY_TARGET])
    out.add_argument("--sets", nargs="+", type=int, default=[0])
    out.add_argument("--limit", type=int, default=0,
                     help="summarise at most N communities per set (a trial)")
    out.add_argument("--concurrency", type=int, default=6)
    out.add_argument("--max-usd", type=float, required=True,
                     help="the stage cap, counted over every paid file of the corpus")
    return out


def main() -> None:
    args = parser().parse_args()
    paid.refuse_uncommitted()
    skipped = asyncio.run(main_async(args))
    if skipped:
        print(paid.stopped_units(skipped, args.max_usd, "summaries"), flush=True)
        raise SystemExit(paid.BUDGET_STOP)


if __name__ == "__main__":
    main()

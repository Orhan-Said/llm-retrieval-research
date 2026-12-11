"""Input sizes and cost quotes per arm, before any paid call.

    python -m lrr.next.global_q.costs --corpus vault-S vault-L

A question's prompts are counted with o200k_base from the stored partition, the
question set and the drafted prompts, and priced with `lrr.prices`. Two outputs per
call: "typical" at an assumed TYPICAL_OUTPUT tokens (thinking included), which the
pilot replaces with a measurement, and "bound" at `lrr.llm.MAX_TOKENS`, the rule of
`lrr.estimates`, which is also each new arm's first reservation. The existing arms
(`long_context`, `gq_rag_ref` = graph_expand) take `lrr.estimates.arm_prompts`
unchanged. Map points are assumed at POINT_TOKENS per batch; summaries at their target.
The source arm packs the C1 texts in the seeded shuffle of each question and repeat
(`arms.shuffled`), which takes more batches than community order, so its quote is the
mean over those shuffles and its reservation the largest of them.
Claude's tokenizer can count more than o200k_base; real costs come from the API's
counts in the answer rows.
"""

from __future__ import annotations

import argparse

import numpy as np

from lrr import estimates
from lrr.arms.base import Bench
from lrr.arms.simple import corpus_dump
from lrr.corpus import count_tokens, load_documents
from lrr.estimates import Prompt, question_cost
from lrr.llm import GENERATOR, MAX_TOKENS
from lrr.next.common import read_rows, run_base, write_rows
from lrr.next.global_q import communities, questions
from lrr.next.global_q.arms import batches_for, pack, shuffled
from lrr.next.global_q.prompts import MAP, REDUCE, SUMMARY, words_for
from lrr.next.global_q.settings import (
    CORPORA,
    LEVELS,
    MAP_BATCH_TOKENS,
    PRIMARY_ARMS,
    REPEATS,
    SLUG,
    SUMMARY_SETS,
    SUMMARY_TARGET,
    SWEEP_TARGETS,
)
from lrr.prices import cost
from lrr.retrieval.index import Index, build_fts

TYPICAL_OUTPUT = 1500  # assumed per call, thinking included; the pilot measures it
POINT_TOKENS = 400  # assumed map points per batch: 5 points of at most 60 words
WRAPPER = count_tokens("<part>\n\n</part>\n\nQuestion: ")  # around a batch or the points

__all__ = ["MAP", "REDUCE", "SUMMARY", "count_tokens"]

# The existing arms this follow-up runs, and the name lrr.estimates quotes each under.
EXISTING = {"long_context": "long_context", "gq_rag_ref": "graph_expand"}


def docs_bench(corpus: str) -> Bench:
    """A bench with the corpus's notes and link graph but no vectors: enough for the
    quotes, which read text only, without embedding the corpus."""
    docs = load_documents(corpus)
    index = Index(corpus, docs, [], np.zeros((0, 1), dtype=np.float32), "none", build_fts([]),
                  communities.vault_of(corpus), {})
    return Bench(index)


def map_reduce_prompts(batch_tokens: list[int], question: int) -> list[Prompt]:
    """One map prompt per batch and the reduce prompt over their points."""
    maps = [Prompt(count_tokens(MAP) + size + question + WRAPPER) for size in batch_tokens]
    points = POINT_TOKENS * len(batch_tokens)
    return [*maps, Prompt(count_tokens(REDUCE) + points + question + WRAPPER)]


def batch_sizes(sizes: list[int]) -> list[int]:
    return [sum(sizes[i] for i in batch) for batch in pack(sizes, MAP_BATCH_TOKENS)]


def shuffled_batches(sizes: list[int], qs: list[dict], repeats: int) -> list[list[int]]:
    """The batch sizes the source arm packs for each question and repeat, in that order."""
    return [batch_sizes(shuffled(sizes, q["id"], repeat)) for q in qs
            for repeat in range(repeats)]


def prompt_sets(name: str, bench: Bench | None, qs: list[dict], sizes: dict[str, list[int]],
                repeats: int = 1) -> list[list[Prompt]]:
    """The prompts of one question of this arm, once per packing the arm can send: one
    per question and repeat for the source arm, else one."""
    if name == "gq_source_mr":
        question = count_tokens(estimates.longest_question(qs))
        return [map_reduce_prompts(batches, question)
                for batches in shuffled_batches(sizes["C1"], qs, repeats)]
    return [arm_prompts(name, bench, qs, sizes)]


def arm_prompts(name: str, bench: Bench | None, qs: list[dict], sizes: dict[str, list[int]],
                repeats: int = 1) -> list[Prompt]:
    """Every prompt one question of this arm sends, as large as the arm makes it.
    `sizes` holds the o200k tokens of each community's raw text, per level. For the
    source arm, the costliest of its shuffles. The two existing arms read the corpus,
    so they need a bench."""
    if name in EXISTING:
        if bench is None:
            raise ValueError(f"{name} is quoted from the corpus, so it needs a bench")
        return estimates.arm_prompts(EXISTING[name], bench, qs)
    question = count_tokens(estimates.longest_question(qs))
    if name == "gq_bm25_mr":
        return map_reduce_prompts([MAP_BATCH_TOKENS] * batches_for(len(sizes["C1"])), question)
    if name == "gq_source_mr":
        return max(prompt_sets(name, bench, qs, sizes, repeats), key=question_cost)
    if name.startswith("gq_community_"):
        level, target = name.removeprefix("gq_community_").split("_t")
        count = len(sizes[level.upper()])
        return map_reduce_prompts(batch_sizes([int(target)] * count), question)
    raise ValueError(f"no quote for arm {name!r}")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def quote(bench: Bench, qs: list[dict], sizes: dict[str, list[int]], output: int,
          arms: tuple[str, ...] = PRIMARY_ARMS, repeats: int = 1) -> list[dict]:
    """Per arm: calls, prompt tokens and USD of one question at `output` tokens a call,
    the mean over the packings the arm sends (`prompt_sets`)."""
    rows = []
    for arm in arms:
        sets = prompt_sets(arm, bench, qs, sizes, repeats)
        rows.append({"arm": arm, "calls": _mean([len(p) for p in sets]),
                     "prompt_tokens": _mean([sum(p.fresh + p.cache_write for p in prompts)
                                             for prompts in sets]),
                     "usd": _mean([question_cost(p, GENERATOR, output) for p in sets])})
    return rows


def long_cached(bench: Bench, qs: list[dict], output: int) -> float:
    """A long-context question after the first: the corpus read from the cache."""
    first = estimates.arm_prompts("long_context", bench, qs)[0]
    return cost(GENERATOR, first.fresh, count_tokens(corpus_dump(bench.index)), 0, output)


def build_quote(texts: list[int], output: int, target: int = SUMMARY_TARGET) -> float:
    """One summary call per community of `texts` tokens."""
    system = count_tokens(SUMMARY.format(words=words_for(target)))
    return sum(cost(GENERATOR, system + size, 0, 0, output) for size in texts)


def level_sizes(corpus: str) -> dict[str, list[int]]:
    rows = sorted(communities.stored(corpus), key=lambda r: (r["level"], r["community"]))
    return {level: [r["tokens"] for r in rows if r["level"] == level] for level in LEVELS}


def stage_quote(corpus: str) -> list[dict]:
    """Per arm: the per-question quote, typical and bound, and the stage total; and one
    row per build. The totals follow the stage plan: every primary arm on every question
    and repeat (long context writes the cache once a repeat), the length variants on
    vault-S, and the summary sets the stage builds."""
    bench, qs, sizes = docs_bench(corpus), questions.load(corpus), level_sizes(corpus)
    repeats, n = REPEATS[corpus], len(qs)
    arms = PRIMARY_ARMS + (tuple(f"gq_community_c1_t{t}" for t in SWEEP_TARGETS)
                           if corpus == "vault-S" else ())
    typical = {r["arm"]: r for r in quote(bench, qs, sizes, TYPICAL_OUTPUT, arms, repeats)}
    bounds = {r["arm"]: r for r in quote(bench, qs, sizes, MAX_TOKENS, arms, repeats)}
    rows = []
    for arm in arms:
        times = repeats if arm in PRIMARY_ARMS else 1
        per_q = typical[arm]["usd"]
        total = per_q * n * times
        if arm == "long_context":
            per_q = long_cached(bench, qs, TYPICAL_OUTPUT)
            total = (typical[arm]["usd"] + per_q * (n - 1)) * times
        rows.append({"corpus": corpus, "kind": "answers", "arm": arm,
                     "calls_per_q": typical[arm]["calls"],
                     "prompt_tokens_per_q": typical[arm]["prompt_tokens"],
                     "quote_typical_usd": per_q, "quote_bound_usd": bounds[arm]["usd"],
                     "questions": n, "repeats": times, "stage_typical_usd": total})
    sets = SUMMARY_SETS[corpus]
    builds = [(level, SUMMARY_TARGET, sets) for level in LEVELS]
    builds += [("C1", t, 1) for t in SWEEP_TARGETS] if corpus == "vault-S" else []
    for level, target, count in builds:
        rows.append({"corpus": corpus, "kind": "build", "arm": f"{level}_t{target}",
                     "communities": len(sizes[level]), "sets": count,
                     "quote_typical_usd": build_quote(sizes[level], TYPICAL_OUTPUT, target),
                     "quote_bound_usd": build_quote(sizes[level], MAX_TOKENS, target),
                     "stage_typical_usd": count * build_quote(sizes[level], TYPICAL_OUTPUT,
                                                              target)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", nargs="+", default=list(CORPORA), choices=CORPORA)
    args = parser.parse_args()
    for corpus in args.corpus:
        base = run_base(corpus=corpus, typical_output=TYPICAL_OUTPUT,
                        point_tokens=POINT_TOKENS)
        rows = [row | base for row in stage_quote(corpus)]
        write_rows(SLUG, f"costs__{corpus}", rows)
        total = sum(row["stage_typical_usd"] for row in rows)
        print(f"costs {corpus}: {len(rows)} rows, stage typical ${total:.3f}", flush=True)


def written(corpus: str) -> list[dict]:
    return read_rows(SLUG, f"costs__{corpus}")


if __name__ == "__main__":
    main()

"""Arms that make at most one model call before answering: no retrieval, the
whole corpus in the prompt, single-shot retrieval, and the two query rewrites."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from lrr import prompts
from lrr.arms.base import Arm, Bench, Outcome, prompts_for
from lrr.embed import embed
from lrr.llm import ask
from lrr.prompts import question_block
from lrr.retrieval import methods
from lrr.retrieval.index import Index
from lrr.retrieval.methods import Retrieved

K = 5  # context blocks handed to the generator
DEPTH = 10  # ranked notes kept for the retrieval metrics


async def closed_book(bench: Bench, q: dict) -> Outcome:
    """No notes at all. On an invented vault this should score zero: it is the
    check that nothing can be answered from what the model already knows. On the
    public set it measures that knowledge, so the prompt is the same neutral text on
    both and does not frame the questions as private documents."""
    reply, call = await ask([("system", prompts.closed_book(prompts_for(bench))),
                             ("human", f"Question: {q['question']}")], "answer")
    return Outcome(reply, calls=[call])


WHOLE_CORPUS = "<the whole corpus>"  # stands in for the dump in result rows
_DUMPS: dict[str, str] = {}


def corpus_text(docs: dict[str, str]) -> str:
    return "\n\n".join(f'<note title="{title}">\n{text}\n</note>' for title, text in docs.items())


def corpus_dump(index: Index) -> str:
    """Byte-identical on every call, which is what lets the provider cache it."""
    if index.corpus not in _DUMPS:
        _DUMPS[index.corpus] = corpus_text(index.docs)
    return _DUMPS[index.corpus]


async def long_context(bench: Bench, q: dict) -> Outcome:
    """Every note in the prompt, in file order. The corpus is one cached block, so
    after the first call the model re-reads it at the cache-read price."""
    human = [{"type": "text", "text": corpus_dump(bench.index),
              "cache_control": {"type": "ephemeral"}},
             {"type": "text", "text": f"Question: {q['question']}"}]
    system = prompts.with_context(prompts_for(bench))
    reply, call = await ask([("system", system), ("human", human)], "answer")
    return Outcome(reply, contexts=[WHOLE_CORPUS], calls=[call])


async def _answer(bench: Bench, q: dict, found: Retrieved, calls: list,
                  trace: dict | None = None) -> Outcome:
    reply, call = await ask([("system", prompts.with_context(prompts_for(bench))),
                             ("human", question_block(q["question"], found.contexts))], "answer")
    return Outcome(reply, found.contexts, found.docs, [*calls, call], found.seconds,
                   {**found.trace, **(trace or {})})


def rag(retrieve: Callable[..., Retrieved]) -> Arm:
    """Retrieve once with a method that needs no model call, then answer."""

    async def arm(bench: Bench, q: dict) -> Outcome:
        async with bench.local:
            found = retrieve(bench.index, q["question"], K, DEPTH)
        return await _answer(bench, q, found, [])

    return arm


async def hyde(bench: Bench, q: dict) -> Outcome:
    """HyDE (Gao et al., 2022): search with the embedding of a made-up answer
    passage instead of the question. Compare with the `dense` arm."""
    passage, call = await ask([("system", prompts.hyde(prompts_for(bench))),
                               ("human", q["question"])], "rewrite")
    async with bench.local:
        start = time.perf_counter()
        vector = embed([passage], bench.index.embedder, query=False, cache=False)[0]
        hits = [i for i, _ in bench.index.dense(vector, DEPTH * 3)]
        found = Retrieved(methods.ranked_docs(bench.index, hits)[:DEPTH],
                          methods.show(bench.index, hits[:K]), time.perf_counter() - start)
    return await _answer(bench, q, found, [call], {"passage": passage})


LIST_MARK = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")


def rewrites(text: str, limit: int = 3) -> list[str]:
    """The model's queries, one per line, without a leading bullet or number.
    Only the marker goes: digits inside a query, such as an incident id, stay."""
    lines = [LIST_MARK.sub("", line).strip() for line in text.splitlines()]
    return [line for line in lines if line][:limit]


async def multi_query(bench: Bench, q: dict) -> Outcome:
    """Three model-written rewrites plus the question, each searched with the
    hybrid retriever and fused by reciprocal rank. Compare with the `hybrid` arm."""
    text, call = await ask([("system", prompts.multi_query(prompts_for(bench))),
                            ("human", q["question"])], "rewrite")
    queries = [q["question"], *rewrites(text)]
    async with bench.local:
        start = time.perf_counter()
        rankings = [[i for i, _ in methods.fused(bench.index, query)] for query in queries]
        hits = [i for i, _ in methods.rrf(rankings)]
        found = Retrieved(methods.ranked_docs(bench.index, hits)[:DEPTH],
                          methods.show(bench.index, hits[:K]), time.perf_counter() - start)
    return await _answer(bench, q, found, [call], {"queries": queries})

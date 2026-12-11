"""First spend estimates per arm: what one question reserves before the arm has
shown what a question really costs (see lrr.budget for how reservations are used).

Derivation. No model call can return more than MAX_TOKENS of output, thinking
included, so one call costs at most

    prompt tokens x input price + MAX_TOKENS x output price,

at Haiku 5.5's long rate when the prompt is over 100K tokens (lrr.prices). A
question's estimate is that sum over every call the arm can make for it, with
each call's prompt taken as large as the arm can make it:

    base   the arm's system prompt plus "Question: " and the longest question
    notes  the K longest notes of the corpus in full, laid out as question_block
           lays out context; every retrieving arm shows at most K pieces, each a
           chunk of a note or a whole note

    closed_book                    1 call:  base
    long_context                   1 call:  base, plus the corpus as a cache write
    bm25 ... graph_ppr, kg_rag     1 call:  base + notes
    hyde, multi_query              2 calls: base + notes each (the rewrite is smaller)
    text2sql                       3 calls: SQL prompt with schema, the retry that
                                   adds the first reply (MAX_TOKENS at most), and
                                   the answer with base + notes
    agentic_*                      MAX_TOOL_TURNS + 1 calls; call i has base + i x notes,
                                   one retrieval added per round

This is an estimate, not a bound: tokens are counted with o200k_base, since
Claude's tokenizer is not available offline and can count more; kg_rag's fact
list and the agent's tool definitions are left out; and an agent can call
several tools in one round. The output term assumes every call uses all of
MAX_TOKENS, which real calls rarely do, and that slack is what covers the rest.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

from lrr.arms.agentic import MAX_TOOL_TURNS
from lrr.arms.base import Bench, prompts_for
from lrr.arms.simple import K, corpus_dump
from lrr.arms.text2sql import build_db, schema
from lrr.corpus import count_tokens
from lrr.llm import GENERATOR, MAX_TOKENS
from lrr.prices import cost
from lrr.prompts import SQL_WRITE, agent, closed_book, question_block, with_context
from lrr.retrieval.index import Index

ONE_SHOT = ("bm25", "dense", "hybrid", "hybrid_rerank", "parent_doc", "graph_expand",
            "graph_ppr", "kg_rag")
REWRITE = ("hyde", "multi_query")
AGENTIC = ("agentic_search", "agentic_vault", "agentic_hybrid")


@dataclass(frozen=True)
class Prompt:
    fresh: int  # tokens billed at the input rate
    cache_write: int = 0  # tokens written to the prompt cache


def question_cost(prompts: list[Prompt], model: str = GENERATOR,
                  output: int = MAX_TOKENS) -> float:
    return sum(cost(model, p.fresh, 0, p.cache_write, output) for p in prompts)


def agent_prompts(base: int, notes: int, rounds: int) -> list[Prompt]:
    return [Prompt(base + i * notes) for i in range(rounds + 1)]


def longest_question(questions: list[dict]) -> str:
    return max((q["question"] for q in questions), key=count_tokens, default="")


def notes_bound(index: Index, questions: list[str]) -> int:
    """Tokens of the K longest notes shown in full around the longest question."""
    shown = [f"[{title}]\n{text}" for title, text in index.docs.items()]
    longest = heapq.nlargest(K, shown, key=count_tokens)
    question = max(questions, key=count_tokens, default="")
    return count_tokens(question_block(question, longest))


def arm_prompts(name: str, bench: Bench, questions: list[dict]) -> list[Prompt]:
    """The prompts of every call one question of this arm can make, as large as they get."""
    index, question = bench.index, longest_question(questions)
    asked = count_tokens(f"Question: {question}")
    source = prompts_for(bench)
    system = count_tokens(with_context(source))
    if name == "closed_book":
        return [Prompt(count_tokens(closed_book(source)) + asked)]
    if name == "long_context":
        return [Prompt(system + asked, count_tokens(corpus_dump(index)))]
    notes = notes_bound(index, [question])
    answer = Prompt(system + notes)
    if name in ONE_SHOT:
        return [answer]
    if name in REWRITE:
        return [answer, answer]
    if name in AGENTIC:
        return agent_prompts(count_tokens(agent(source)) + asked, notes, MAX_TOOL_TURNS)
    if name == "text2sql" and index.vault is not None:
        sql = count_tokens(SQL_WRITE.format(schema=schema(build_db(index.vault)))) + asked
        return [Prompt(sql), Prompt(sql + MAX_TOKENS), answer]
    raise ValueError(f"no estimate for arm {name!r} on {index.corpus}")


def first_estimate(name: str, bench: Bench, questions: list[dict]) -> float:
    return question_cost(arm_prompts(name, bench, questions))

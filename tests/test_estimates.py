import dataclasses

import pytest

from lrr import estimates
from lrr.arms.agentic import MAX_TOOL_TURNS
from lrr.arms.base import Bench
from lrr.arms.simple import corpus_dump
from lrr.corpus import count_tokens
from lrr.estimates import Prompt, agent_prompts, arm_prompts, first_estimate, question_cost
from lrr.prompts import VAULT, WIKIPEDIA, closed_book, with_context

QUESTIONS = [{"question": "kiwi?"}, {"question": "Which project depends on the mango note?"}]


def test_every_call_is_priced_with_a_full_max_tokens_reply():
    # 2 x (1000 * $0.10 + 16000 * $0.50) per million
    assert question_cost([Prompt(1000), Prompt(1000)]) == pytest.approx(0.0162)


def test_a_prompt_over_100k_tokens_is_priced_at_the_long_rate():
    # (200000 * $0.10 + 16000 * $0.50) * 5 per million
    assert question_cost([Prompt(200_000)]) == pytest.approx(0.14)


def test_a_cache_write_is_priced_at_the_cache_write_rate():
    # (100 * $0.10 + 60000 * $0.125 + 16000 * $0.50) per million
    assert question_cost([Prompt(100, cache_write=60_000)]) == pytest.approx(0.01551)


def test_each_agent_round_can_add_one_more_retrieval_to_the_prompt():
    assert agent_prompts(base=100, notes=10, rounds=3) == [
        Prompt(100), Prompt(110), Prompt(120), Prompt(130)]


def test_arms_are_estimated_by_how_many_calls_they_can_make(bench):
    calls = {name: len(arm_prompts(name, bench, QUESTIONS))
             for name in ("closed_book", "long_context", "bm25", "parent_doc", "kg_rag", "hyde",
                          "multi_query", "text2sql", "agentic_search", "agentic_hybrid")}
    assert calls == {"closed_book": 1, "long_context": 1, "bm25": 1, "parent_doc": 1,
                     "kg_rag": 1, "hyde": 2, "multi_query": 2, "text2sql": 3,
                     "agentic_search": MAX_TOOL_TURNS + 1, "agentic_hybrid": MAX_TOOL_TURNS + 1}


def test_long_context_writes_the_whole_corpus_to_the_cache(bench):
    [prompt] = arm_prompts("long_context", bench, QUESTIONS)
    assert prompt.cache_write == count_tokens(corpus_dump(bench.index))


def test_the_notes_bound_is_the_k_longest_notes_in_full(bench):
    # the toy vault has four notes, fewer than K, so the bound shows all of them
    assert estimates.notes_bound(bench.index, ["x"]) == count_tokens(estimates.question_block(
        "x", [f"[{t}]\n{text}" for t, text in bench.index.docs.items()]))


def test_first_estimate_is_the_cost_of_those_prompts(bench):
    assert first_estimate("bm25", bench, QUESTIONS) == question_cost(
        arm_prompts("bm25", bench, QUESTIONS))
    assert first_estimate("agentic_vault", bench, QUESTIONS) > first_estimate(
        "bm25", bench, QUESTIONS)


def test_an_unknown_arm_has_no_estimate(bench):
    with pytest.raises(ValueError, match="no estimate"):
        arm_prompts("nonsense", bench, QUESTIONS)


def test_the_public_set_is_estimated_with_its_own_prompts(bench):
    public = Bench(dataclasses.replace(bench.index, corpus="musique", vault=None))
    asked = count_tokens("Question: Which project depends on the mango note?")
    [vault] = arm_prompts("long_context", bench, QUESTIONS)
    [wiki] = arm_prompts("long_context", public, QUESTIONS)
    assert (vault.fresh, wiki.fresh) == (count_tokens(with_context(VAULT)) + asked,
                                         count_tokens(with_context(WIKIPEDIA)) + asked)
    [closed] = arm_prompts("closed_book", public, QUESTIONS)
    assert closed.fresh == count_tokens(closed_book(WIKIPEDIA)) + asked

import asyncio
import dataclasses

import pytest
from toy import NOTES, FakeAsk

from lrr.arms import simple
from lrr.arms.base import Bench
from lrr.prompts import VAULT, WIKIPEDIA, closed_book, hyde, multi_query, with_context
from lrr.retrieval import methods


@pytest.fixture
def ask(monkeypatch):
    def install(*replies: str) -> FakeAsk:
        fake = FakeAsk(*replies)
        monkeypatch.setattr(simple, "ask", fake)
        return fake
    return install


def run(arm, bench, question):
    return asyncio.run(arm(bench, {"question": question}))


def test_closed_book_sends_the_question_and_no_notes(bench, ask):
    fake = ask("ANSWER: NOT_FOUND")
    outcome = run(simple.closed_book, bench, "Who leads Alpha?")
    messages, purpose = fake.seen[0]
    assert messages[1] == ("human", "Question: Who leads Alpha?")
    assert purpose == "answer"
    assert (outcome.reply, outcome.contexts, outcome.docs) == ("ANSWER: NOT_FOUND", [], [])


def test_long_context_puts_every_note_in_one_cached_block(bench, ask):
    fake = ask("ANSWER: Delta")
    outcome = run(simple.long_context, bench, "Who leads Alpha?")
    corpus, question = fake.seen[0][0][1][1]
    assert corpus["cache_control"] == {"type": "ephemeral"}
    assert corpus["text"].startswith('<note title="Alpha">\n---\ntype: project')
    assert all(f'<note title="{title}">' in corpus["text"] for title in NOTES)
    assert question == {"type": "text", "text": "Question: Who leads Alpha?"}
    assert outcome.contexts == [simple.WHOLE_CORPUS]


def test_the_corpus_block_is_identical_on_every_call(bench):
    assert simple.corpus_dump(bench.index) is simple.corpus_dump(bench.index)


def test_rag_shows_the_retrieved_notes_best_first(bench, ask):
    fake = ask("Beta mentions it twice.\nANSWER: Beta")
    outcome = run(simple.rag(methods.bm25), bench, "kiwi")
    assert outcome.docs == ["Beta", "Alpha"]
    human = fake.seen[0][0][1][1]
    assert human.startswith(f"<note 1>\n[Beta]\n{NOTES['Beta']}\n</note 1>")
    assert human.endswith("Question: kiwi")
    assert len(outcome.calls) == 1
    assert outcome.calls[0].usd == 0.002


def test_hyde_searches_with_the_invented_passage_not_the_question(bench, ask):
    fake = ask("The outage came from a mango supply problem.", "ANSWER: mango shortage")
    outcome = run(simple.hyde, bench, "What broke kiwi?")
    assert [purpose for _, purpose in fake.seen] == ["rewrite", "answer"]
    assert outcome.docs[0] == "Gamma"  # the passage is about mango; the question says kiwi
    assert outcome.trace["passage"] == "The outage came from a mango supply problem."
    assert len(outcome.calls) == 2


def test_multi_query_searches_the_question_and_each_rewrite(bench, ask):
    ask("1. mango shortage\n2. kiwi budget\n3. Alpha dependencies", "ANSWER: Gamma")
    outcome = run(simple.multi_query, bench, "kiwi")
    assert outcome.trace["queries"] == ["kiwi", "mango shortage", "kiwi budget",
                                        "Alpha dependencies"]
    assert set(outcome.docs) == set(NOTES)  # the rewrites reach notes that "kiwi" alone misses
    assert "Gamma" not in methods.bm25(bench.index, "kiwi").docs


def public(bench) -> Bench:
    """The toy corpus posing as the public set: no vault, the name musique."""
    return Bench(dataclasses.replace(bench.index, corpus="musique", vault=None))


def test_every_one_shot_arm_on_the_public_set_uses_the_wikipedia_prompts(bench, ask):
    fake = ask("kiwi", "ANSWER: Beta")
    for arm in (simple.closed_book, simple.long_context, simple.rag(methods.bm25),
                simple.hyde, simple.multi_query):
        run(arm, public(bench), "kiwi")
    systems = [messages[0][1] for messages, _ in fake.seen]
    assert systems == [closed_book(WIKIPEDIA), with_context(WIKIPEDIA),
                       with_context(WIKIPEDIA), hyde(WIKIPEDIA), with_context(WIKIPEDIA),
                       multi_query(WIKIPEDIA), with_context(WIKIPEDIA)]


def test_on_the_vault_the_arms_keep_the_vault_prompts(bench, ask):
    fake = ask("ANSWER: Beta")
    run(simple.closed_book, bench, "kiwi")
    run(simple.rag(methods.bm25), bench, "kiwi")
    assert [m[0][1] for m, _ in fake.seen] == [closed_book(VAULT), with_context(VAULT)]

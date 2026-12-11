import asyncio
import dataclasses

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from toy import NOTES

from lrr.arms import agentic
from lrr.arms.base import Bench
from lrr.llm import recording
from lrr.prompts import OUT_OF_LOOKUPS, VAULT, WIKIPEDIA, agent, with_context

# 1000 prompt and 200 output tokens: $0.0002 a turn at Haiku 5.5 prices
USAGE = {"usage": {"input_tokens": 1000, "output_tokens": 200}}


class FakeModel:
    """Replays scripted turns. With tools bound it may ask for them; without, it answers.
    Every reply carries usage, as a real one does. `fail_at` makes that turn raise."""

    def __init__(self, script: list[AIMessage], bound: bool = False, log: list | None = None,
                 fail_at: int = 0):
        self.script, self.bound, self.log = script, bound, [] if log is None else log
        self.fail_at = fail_at

    def bind_tools(self, _tools):
        return FakeModel(self.script, True, self.log, self.fail_at)

    async def ainvoke(self, messages):
        self.log.append((self.bound, messages))
        if len(self.log) == self.fail_at:
            raise ConnectionError("overloaded after retries")
        if not self.bound:
            return AIMessage(content="Nothing conclusive.\nANSWER: NOT_FOUND",
                             response_metadata=USAGE)
        turn = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        # A real reply is a new message every time; the graph merges messages by id.
        calls = [{**c, "id": f"{c['id']}-{len(self.log)}"} for c in turn.tool_calls]
        return AIMessage(content=turn.content, tool_calls=calls, response_metadata=USAGE)


def call(name: str, n: int, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"t{n}"}])


def run(bench, monkeypatch, script):
    model = FakeModel(script)
    monkeypatch.setattr(agentic, "chat", lambda: model)
    arm = agentic.make_agent(agentic.local_tools(bench))
    return asyncio.run(ask(arm, bench)), model


async def ask(arm, bench):
    return await arm(bench, {"question": "What does kiwi depend on?"})


def test_the_agent_searches_reads_and_then_answers(bench, monkeypatch):
    outcome, model = run(bench, monkeypatch, [
        call("search_notes", 1, query="kiwi"), call("read_note", 2, title="Gamma"),
        AIMessage(content="Alpha depends on Gamma.\nANSWER: Gamma")])
    assert outcome.reply.endswith("ANSWER: Gamma")
    shown = sum(len(c) for c in outcome.contexts)
    assert outcome.trace == {"tool_turns": 2, "tool_calls": 2, "tool_chars": shown, "steps": [
        {"tool": "search_notes", "args": {"query": "kiwi"}},
        {"tool": "read_note", "args": {"title": "Gamma"}}]}
    assert outcome.ranked is False  # notes in the order the agent happened to see them
    # in the order their text was shown: the search returned all four notes, best first
    assert outcome.docs == ["Beta", "Alpha", "Gamma", "Delta"]
    assert outcome.contexts[0].startswith(f"[Beta]\n{NOTES['Beta']}")
    assert outcome.contexts[1] == f"[Gamma]\n{NOTES['Gamma']}"
    assert len(outcome.calls) == 3
    assert all(bound for bound, _ in model.log)


def test_a_wrong_title_gets_a_hint_instead_of_an_error(bench, monkeypatch):
    outcome, _ = run(bench, monkeypatch, [
        call("read_note", 1, title="Gam"), AIMessage(content="ANSWER: NOT_FOUND")])
    assert outcome.contexts == ['No note is titled "Gam". Closest titles: Gamma.']
    assert outcome.docs == []


def test_after_the_last_round_the_model_must_answer_without_tools(bench, monkeypatch):
    outcome, model = run(bench, monkeypatch, [call("search_notes", 1, query="kiwi")])
    assert agentic.MAX_TOOL_TURNS == 8
    assert outcome.trace["tool_turns"] == agentic.MAX_TOOL_TURNS
    assert len(outcome.calls) == agentic.MAX_TOOL_TURNS + 1
    bound, final = model.log[-1]
    assert bound is False
    assert isinstance(final[1], HumanMessage)
    assert final[1].content.startswith(OUT_OF_LOOKUPS)
    assert "<note 1>\n[Beta]" in final[1].content
    assert final[1].content.endswith("Question: What does kiwi depend on?")
    assert outcome.reply.endswith("ANSWER: NOT_FOUND")


def test_turns_paid_for_before_a_failing_turn_reach_the_question_recorder(bench, monkeypatch):
    model = FakeModel([call("search_notes", 1, query="kiwi")], fail_at=3)
    monkeypatch.setattr(agentic, "chat", lambda: model)
    arm = agentic.make_agent(agentic.local_tools(bench))
    with recording() as calls, pytest.raises(ConnectionError):
        asyncio.run(ask(arm, bench))
    assert [c.purpose for c in calls] == ["agent", "agent"]  # the third turn raised
    assert sum(c.usd for c in calls) == pytest.approx(2 * (1000 * 0.10 + 200 * 0.50) / 1e6)


def test_a_note_counts_as_found_only_when_a_tool_showed_its_text():
    known = dict.fromkeys(["Alpha", "Beta", "Gamma", "Delta"], "")
    messages = [
        ToolMessage(name="list_notes", tool_call_id="1",
                    content="2 notes match:\n- [Beta] (project)"),
        ToolMessage(name="get_links", tool_call_id="2",
                    content="[Alpha] links to 1 notes:\n- [Gamma]"),
        ToolMessage(name="get_backlinks", tool_call_id="3",
                    content="1 notes link to [Alpha]:\n- [Delta]: Delta wrote about [[Alpha]]."),
        ToolMessage(name="query_frontmatter", tool_call_id="4",
                    content="1 notes match:\n- [Alpha] status: active | lead: Delta"),
        ToolMessage(name="search_notes", tool_call_id="5",
                    content=[{"type": "text", "text": "[Gamma]\nRoot cause\n\n---\n\n[Nope]\nx"}]),
    ]
    assert agentic.shown_notes(messages, known) == ["Delta", "Alpha", "Gamma"]


def several(n: int, *calls: tuple[str, dict]) -> AIMessage:
    """One model turn that asks for several tools at once (parallel tool use)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"t{n}{i}"}
                                            for i, (name, args) in enumerate(calls)])


def test_every_tool_call_is_counted_not_only_the_turns(bench, monkeypatch):
    outcome, _ = run(bench, monkeypatch, [
        several(1, ("read_note", {"title": "Gamma"}), ("read_note", {"title": "Beta"}),
                ("search_notes", {"query": "mango"})),
        AIMessage(content="ANSWER: Gamma")])
    assert (outcome.trace["tool_turns"], outcome.trace["tool_calls"]) == (1, 3)


def test_tool_output_past_the_question_limit_is_cut_and_the_model_is_told(bench, monkeypatch):
    gamma = f"[Gamma]\n{NOTES['Gamma']}"
    alpha = f"[Alpha]\n{NOTES['Alpha']}"
    monkeypatch.setattr(agentic, "MAX_TOOL_CHARS", len(gamma) + 10)
    outcome, model = run(bench, monkeypatch, [
        call("read_note", 1, title="Gamma"), call("read_note", 2, title="Alpha"),
        AIMessage(content="ANSWER: Gamma")])
    cut = (f"{alpha[:10]}\n[cut: {len(alpha) - 10} more characters of this result were not "
           f"shown; this question's tool output is limited to {len(gamma) + 10} characters]")
    assert outcome.contexts == [gamma, cut]
    # the limit is used up, so the third model call gets no tools and must answer
    assert [bound for bound, _ in model.log] == [True, True, False]
    assert f"<note 2>\n{cut}\n</note 2>" in model.log[2][1][1].content
    assert outcome.trace["tool_chars"] == len(gamma) + 10
    assert outcome.trace["tool_calls"] == 2


def test_the_tool_output_limit_is_about_eight_top_five_retrievals():
    # 5 chunks x 256 tokens x 8 turns x 3.7 characters a token (measured on vault-S)
    assert agentic.MAX_TOOL_CHARS == 40_000


def test_on_the_public_set_the_agent_is_told_about_wikipedia_passages(bench, monkeypatch):
    public = Bench(dataclasses.replace(bench.index, corpus="musique", vault=None))
    model = FakeModel([call("search_notes", 1, query="kiwi")])
    monkeypatch.setattr(agentic, "chat", lambda: model)
    arm = agentic.make_agent(agentic.local_tools(public))
    asyncio.run(ask(arm, public))
    first, last = model.log[0][1], model.log[-1][1]
    assert first[0].content == agent(WIKIPEDIA)
    assert last[0].content == with_context(WIKIPEDIA)


def test_on_the_vault_the_agent_keeps_the_vault_prompts(bench, monkeypatch):
    _, model = run(bench, monkeypatch, [call("search_notes", 1, query="kiwi")])
    assert model.log[0][1][0].content == agent(VAULT)
    assert model.log[-1][1][0].content == with_context(VAULT)

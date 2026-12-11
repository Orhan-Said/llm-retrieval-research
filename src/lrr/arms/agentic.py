"""Agentic retrieval: the model decides what to look up, in a LangGraph loop.

The loop has three nodes. `model` asks the generator for the next step; `tools`
runs whatever it asked for, and `clip` cuts the results once the question's tool
output passes MAX_TOOL_CHARS. The model may ask for tools on MAX_TOOL_TURNS turns,
and in one turn it may ask for several (parallel tool use), so the turn cap does
not cap lookups: the character limit is what bounds what a question can read.
Once either is used up, the model gets one last request, without tools, and has
to answer from what the lookups returned.

The notes an agent shows are not a ranking: they come in the order the agent saw
them, and an agent that reads more shows more. The outcome says so (ranked=False),
and the runner scores them as notes shown, not with rank metrics.

Three arms share the loop and differ only in their tools:
  agentic_search  keyword search and read_note, served by the vault MCP server
  agentic_vault   the same plus links, backlinks, tag lists and frontmatter queries
  agentic_hybrid  hybrid (BM25 + dense) search and read_note, in process
"""

from __future__ import annotations

import operator
import re
import time
from typing import Annotated, Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from lrr.arms.base import Arm, Bench, Outcome, prompts_for
from lrr.llm import Call, chat, record, text_of
from lrr.prompts import OUT_OF_LOOKUPS, agent, question_block, with_context
from lrr.retrieval import methods

# Model turns that may ask for tools; each can ask for any number of them.
MAX_TOOL_TURNS = 8
# Characters of tool output a question may feed back to the model. A retrieving
# arm shows five 256-token chunks; eight turns of that is 10,240 tokens, about
# 37,700 characters at the 3.7 characters an o200k token measured on vault-S.
# 40,000 lets the agent read about as much as eight top-5 retrievals (or the
# thirteen longest vault-S notes in full, 2,930 characters at most), and keeps
# every prompt far below the 100K tokens where the long-context rate starts.
MAX_TOOL_CHARS = 40_000
# A note counts as retrieved when a tool showed some of its text: a search passage
# or a full read ("[Title]" on its own line), a backlink line or a frontmatter row
# ("- [Title]: ..." / "- [Title] field: ..."). A bare title in a list does not count.
SHOWN = re.compile(r"^\[([^\[\]\n]+)\]$|^- \[([^\[\]\n]+)\][: ] ?\S", re.MULTILINE)
CONTENT_TOOLS = {"search_notes", "read_note", "get_backlinks", "query_frontmatter"}


class State(MessagesState):
    question: str
    calls: Annotated[list[Call], operator.add]
    tool_chars: int  # tool output shown to the model so far, truncation notes left out
    answer_prompt: str  # the system prompt of the last request, made without tools


def tool_turns_used(messages: list) -> int:
    """Model turns so far that asked for at least one tool."""
    return sum(1 for m in messages if isinstance(m, AIMessage) and m.tool_calls)


def out_of_lookups(state: State) -> bool:
    return (tool_turns_used(state["messages"]) >= MAX_TOOL_TURNS
            or state.get("tool_chars", 0) >= MAX_TOOL_CHARS)


def clip(messages: list[ToolMessage], used: int, limit: int) -> tuple[list[ToolMessage], int]:
    """Tool results as the model may see them, given `used` characters already shown.
    A result past the limit is cut, with a note, so the model knows text is missing."""
    out: list[ToolMessage] = []
    for message in messages:
        text = tool_text(message)
        room = max(limit - used, 0)
        if len(text) <= room:
            out.append(message)
            used += len(text)
            continue
        note = (f"[cut: {len(text) - room} more characters of this result were not shown; "
                f"this question's tool output is limited to {limit} characters]")
        kept = "\n".join(part for part in (text[:room], note) if part)
        out.append(message.model_copy(update={"content": kept}))
        used = limit
    return out, used


def latest_results(messages: list) -> list[ToolMessage]:
    """The tool results after the last model turn."""
    tail: list[ToolMessage] = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        tail.append(message)
    return tail[::-1]


def build_loop(tools: list[BaseTool]) -> Any:
    model = chat()
    with_tools = model.bind_tools(tools)

    async def model_node(state: State) -> dict:
        start = time.perf_counter()
        if not out_of_lookups(state):
            reply = await with_tools.ainvoke(state["messages"])
        else:
            # Out of lookups: a new request that holds only the question and what the
            # tools returned. The earlier turns are not replayed, so no tool is
            # offered and no thinking block from a different request is sent back.
            found = [tool_text(m) for m in state["messages"] if isinstance(m, ToolMessage)]
            reply = await model.ainvoke([
                SystemMessage(state["answer_prompt"]),
                HumanMessage(f"{OUT_OF_LOOKUPS}\n\n{question_block(state['question'], found)}")])
        return {"messages": [reply], "calls": [record(reply, "agent", time.perf_counter() - start)]}

    def clip_node(state: State) -> dict:
        # Same message ids, so the reducer replaces the results instead of adding them.
        kept, used = clip(latest_results(state["messages"]), state.get("tool_chars", 0),
                          MAX_TOOL_CHARS)
        return {"messages": kept, "tool_chars": used}

    def route(state: State) -> str:
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    graph = StateGraph(State)
    graph.add_node("model", model_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("clip", clip_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "clip")
    graph.add_edge("clip", "model")
    return graph.compile()


def shown_notes(messages: list, known: dict[str, str]) -> list[str]:
    seen: list[str] = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.name in CONTENT_TOOLS:
            for a, b in SHOWN.findall(tool_text(message)):
                title = a or b
                if title in known and title not in seen:
                    seen.append(title)
    return seen


def tool_text(message: ToolMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b)
                     for b in message.content)


def make_agent(tools: list[BaseTool]) -> Arm:
    loop = build_loop(tools)

    async def arm(bench: Bench, q: dict) -> Outcome:
        source = prompts_for(bench)
        state = await loop.ainvoke(
            {"messages": [SystemMessage(agent(source)), HumanMessage(f"Question: {q['question']}")],
             "question": q["question"], "calls": [], "tool_chars": 0,
             "answer_prompt": with_context(source)},
            config={"recursion_limit": 4 * MAX_TOOL_TURNS + 8})
        messages = state["messages"]
        final = next(m for m in reversed(messages) if isinstance(m, AIMessage))
        outputs = [tool_text(m) for m in messages if isinstance(m, ToolMessage)]
        steps = [{"tool": c["name"], "args": c["args"]} for m in messages
                 if isinstance(m, AIMessage) for c in m.tool_calls]
        trace = {"steps": steps, "tool_turns": tool_turns_used(messages),
                 "tool_calls": len(steps), "tool_chars": state["tool_chars"]}
        return Outcome(text_of(final), outputs, shown_notes(messages, bench.index.docs),
                       state["calls"], trace=trace, ranked=False)

    return arm


def local_tools(bench: Bench) -> list[BaseTool]:
    """Hybrid search and read_note without a server, on the index every arm shares."""

    @tool
    async def search_notes(query: str) -> str:
        """Search all notes by meaning and by keyword. Returns the five best
        passages, each headed by its note title in [brackets]."""
        async with bench.local:
            hits = [i for i, _ in methods.fused(bench.index, query)][:5]
        return "\n\n---\n\n".join(methods.show(bench.index, hits)) or "No matches."

    @tool
    async def read_note(title: str) -> str:
        """Return the full Markdown of one note, frontmatter included, by its exact title."""
        if title in bench.index.docs:
            return f"[{title}]\n{bench.index.docs[title]}"
        near = [t for t in bench.index.docs if title.lower() in t.lower()][:5]
        hint = f" Closest titles: {'; '.join(near)}." if near else ""
        return f'No note is titled "{title}".{hint}'

    return [search_notes, read_note]

"""The generator model: one client, and a usage record for every call it answers.

Claude Haiku 5.5 runs with its API defaults: no sampling parameters (the model
rejects them) and no `thinking` or `effort` field, so it thinks adaptively at
effort medium (see THINKING). Answers are therefore not reproducible bit for
bit, which is why every arm is run three times.

Facts below were read from Anthropic's API reference (the model page of Claude
Haiku 5.5, the guide on migrating to it and its checklist on `max_tokens`) and from
the installed langchain-anthropic 1.9.0 (chat_models.py, `_create_usage_metadata`).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from lrr.egress import quiet
from lrr.keys import api_key, hidden_from_env
from lrr.prices import cost

GENERATOR = "claude-haiku-5-5"
# Set here so that a gateway configured in the shell (ANTHROPIC_BASE_URL) is never used.
ANTHROPIC_URL = "https://api.anthropic.com"
# Also read from the shell, and hidden while the client is built: langchain-anthropic
# 1.9.0 takes its base URL from ANTHROPIC_API_URL or ANTHROPIC_BASE_URL and a proxy for
# every call from ANTHROPIC_PROXY (chat_models.py, `_resolve_gateway` and the
# `anthropic_proxy` field); anthropic 2.18.0 merges ANTHROPIC_CUSTOM_HEADERS into every
# request and reads ANTHROPIC_AUTH_TOKEN (_client.py). A proxy would see the key and
# every prompt; a header such as `anthropic-beta` would change what the model does.
SHELL_SETTINGS = ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_URL", "ANTHROPIC_PROXY",
                  "ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_AUTH_TOKEN")
# Not sent: the model's default. models.md: "Adaptive thinking only, on by default ...
# `effort` from `low` through `max`, default `medium`."
THINKING = "adaptive, effort medium (the API default for claude-haiku-5-5)"
# Thinking counts toward max_tokens and a reply that runs out stops with
# stop_reason "max_tokens" (model-migration.md, Haiku 5.5). The model allows 128K of
# output, but above about 16K a request must stream (model-migration.md checklist),
# and these calls do not stream. 16000 leaves room for a long think plus the answer.
MAX_TOKENS = 16_000
TRUNCATED = "max_tokens"


class MissingUsage(RuntimeError):
    """A reply that reports no token usage cannot be priced; pricing it at zero
    would let a run go past its spend cap without noticing."""


@dataclass(frozen=True)
class Call:
    purpose: str
    model: str
    fresh_input: int  # prompt tokens billed at the full rate
    cache_read: int
    cache_write: int
    output: int  # includes thinking tokens, which are billed as output
    seconds: float
    usd: float
    stop_reason: str = ""  # as the API reported it; "max_tokens" means cut off


# The calls of the question in flight. Set per asyncio task by `recording`, so a
# question that raises halfway still accounts for the calls it already paid for.
_RECORDER: ContextVar[list[Call] | None] = ContextVar("lrr_recorder", default=None)


@contextmanager
def recording() -> Iterator[list[Call]]:
    """Collect every Call that `record` makes inside this block (and in tasks it starts)."""
    calls: list[Call] = []
    token = _RECORDER.set(calls)
    try:
        yield calls
    finally:
        _RECORDER.reset(token)


@lru_cache(maxsize=4)
def chat(model: str = GENERATOR) -> ChatAnthropic:
    quiet()  # no LangSmith tracing of prompts, whatever the shell asks for
    with hidden_from_env(SHELL_SETTINGS):
        client = ChatAnthropic(model_name=model, max_tokens_to_sample=MAX_TOKENS,
                               base_url=ANTHROPIC_URL,
                               api_key=SecretStr(api_key("ANTHROPIC_API_KEY")),
                               max_retries=6, timeout=600, stop=None)
        # The SDK client is built on first use; build it now, while the shell's
        # settings are hidden, so that it cannot read them later.
        _ = client._async_client
    return client


def text_of(message: AIMessage) -> str:
    """The text blocks of a reply, without thinking or tool-call blocks."""
    if isinstance(message.content, str):
        return message.content
    parts = [b.get("text", "") for b in message.content
             if isinstance(b, dict) and b.get("type") == "text"]
    return "".join(parts)


def _usage(message: AIMessage) -> tuple[int, int, int, int]:
    """(fresh input, cache read, cache write, output) tokens.

    First the API's own usage dict, which langchain_core copies into
    response_metadata; else the message's usage_metadata, whose input_tokens
    already include the cached tokens and whose output_tokens include thinking
    (langchain-anthropic `_create_usage_metadata`). Neither: raise.
    """
    raw: dict[str, Any] = (message.response_metadata or {}).get("usage") or {}
    if raw:
        return (int(raw.get("input_tokens") or 0), int(raw.get("cache_read_input_tokens") or 0),
                int(raw.get("cache_creation_input_tokens") or 0),
                int(raw.get("output_tokens") or 0))
    meta = message.usage_metadata
    if not meta:
        raise MissingUsage("the reply carries no token usage, so it cannot be priced")
    details: dict[str, Any] = dict(meta.get("input_token_details") or {})
    read = int(details.get("cache_read") or 0)
    write = sum(int(details.get(k) or 0) for k in
                ("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"))
    return meta["input_tokens"] - read - write, read, write, meta["output_tokens"]


def stop_reason(message: AIMessage) -> str:
    meta = message.response_metadata or {}
    return str(meta.get("stop_reason") or meta.get("finish_reason") or "")


def record(message: AIMessage, purpose: str, seconds: float, model: str = GENERATOR) -> Call:
    """Token counts as the API reported them, priced from the list prices."""
    fresh, read, write, output = _usage(message)
    call = Call(purpose, model, fresh, read, write, output, round(seconds, 4),
                cost(model, fresh, read, write, output), stop_reason(message))
    calls = _RECORDER.get()
    if calls is not None:
        calls.append(call)
    return call


async def ask(messages: list, purpose: str, model: str = GENERATOR) -> tuple[str, Call]:
    start = time.perf_counter()
    reply = await chat(model).ainvoke(messages)
    return text_of(reply), record(reply, purpose, time.perf_counter() - start, model)

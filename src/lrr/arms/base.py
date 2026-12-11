"""What every generation arm returns, and what arms share while they run."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from lrr.llm import Call
from lrr.prompts import Source, source_for
from lrr.retrieval.index import Index


@dataclass
class Outcome:
    reply: str  # the model's full text; the ANSWER line is parsed from it later
    contexts: list[str] = field(default_factory=list)  # what the generator was shown
    docs: list[str] = field(default_factory=list)  # ranked notes found, when the arm retrieves
    calls: list[Call] = field(default_factory=list)
    retrieval_s: float = 0.0  # local search time, without model calls
    trace: dict = field(default_factory=dict)
    # False when docs are not a ranking but every note shown, in the order seen
    # (the agents): rank metrics such as recall@k then do not apply.
    ranked: bool = True


@dataclass
class Bench:
    """One corpus, indexed once, shared by all arms. `local` serialises use of the
    local embedding and reranking models, which are not safe to call concurrently."""

    index: Index
    local: asyncio.Lock = field(default_factory=asyncio.Lock)


Arm = Callable[[Bench, dict], Awaitable[Outcome]]


def prompts_for(bench: Bench) -> Source:
    """The prompt wording for the bench's corpus (lrr.prompts.Source)."""
    return source_for(bench.index.corpus, bench.index.vault is not None)

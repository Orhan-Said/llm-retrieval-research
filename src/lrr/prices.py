"""List prices in USD per million tokens, read from the vendors' pricing pages on
2026-12-09. Costs in the results are computed from the token counts the APIs
return and these prices, so they can be recomputed if a price changes.

Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
OpenAI:    https://platform.openai.com/docs/pricing
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cached_input: float  # reading a cached prefix
    cache_write: float = 0.0  # writing a prefix to the cache (Anthropic, 5-minute cache)
    long_from: int = 0  # prompts longer than this many tokens use the long rate card
    long_factor: float = 1.0


PRICES = {
    # Claude Haiku 5.5: a second rate card applies when the prompt exceeds 100K tokens.
    "claude-haiku-5-5": Price(0.10, 0.50, cached_input=0.010, cache_write=0.125,
                              long_from=100_000, long_factor=5.0),
    "gpt-5.4-nano": Price(0.20, 1.25, cached_input=0.02),
    "gpt-5.4-mini": Price(0.75, 4.50, cached_input=0.075),
}


def cost(model: str, fresh_input: int, cached_input: int, cache_write: int,
         output: int) -> float:
    """USD for one call. `fresh_input` excludes tokens read from or written to a cache."""
    price = PRICES[model]
    prompt = fresh_input + cached_input + cache_write
    factor = price.long_factor if price.long_from and prompt > price.long_from else 1.0
    total = (fresh_input * price.input + cached_input * price.cached_input
             + cache_write * price.cache_write + output * price.output)
    return total * factor / 1_000_000


FAMILY = {"claude-haiku-5-5": "anthropic", "gpt-5.4-nano": "openai", "gpt-5.4-mini": "openai"}


def check_independent(generator: str, judge: str) -> None:
    """The judge must not come from the vendor whose model wrote the answers: a
    model grading its own family's output shares that family's blind spots."""
    if FAMILY[generator] == FAMILY[judge]:
        raise ValueError(f"judge {judge} and generator {generator} are both "
                         f"{FAMILY[judge]} models; pick a judge from another vendor")

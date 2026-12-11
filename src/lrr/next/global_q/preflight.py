"""One cheap call that records the account's rate-limit headers before a paid stage.

    python -m lrr.next.global_q.preflight --corpus vault-L --max-usd 8.00

The headers are read through the generator's own client (`lrr.llm.chat()`, built with
the study's key handling and egress settings) as a raw response; every header whose
name starts with `anthropic-ratelimit` is kept. The call is priced from the usage the
API returns and written, with its cost, to `preflight__<corpus>`, so it counts toward
the stage cap. On vault-L the question concurrency follows a fixed formula from the
input-tokens-per-minute limit: one question slot sends at most four map calls of about
8,200 tokens, about 246,000 input tokens a minute.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import asdict

from lrr.budget import Estimate
from lrr.llm import GENERATOR, Call, chat
from lrr.next.common import append_row, read_rows, run_base
from lrr.next.global_q import paid
from lrr.next.global_q.settings import (
    CONCURRENCY_MAX,
    CONCURRENCY_NO_HEADER,
    CONCURRENCY_S,
    ITPM_HEADER,
    SLUG,
    TOKENS_PER_SLOT,
)
from lrr.prices import cost

PROMPT = "Reply with the single word OK."
PREFLIGHT_TOKENS = 16  # the reply is one word
RESERVE = 0.001  # far above one call of about 20 tokens each way


def concurrency(headers: dict[str, str], corpus: str) -> int:
    """Questions in flight: 6 on vault-S; on vault-L floor(itpm / 250,000) clamped to 1..6,
    or 2 when the header is absent."""
    if corpus != "vault-L":
        return CONCURRENCY_S
    limit = headers.get(ITPM_HEADER)
    if limit is None:
        return CONCURRENCY_NO_HEADER
    return max(1, min(CONCURRENCY_MAX, int(limit) // TOKENS_PER_SLOT))


def concurrency_for(corpus: str) -> int:
    """The concurrency the last preflight row of the corpus set, else the formula's
    answer without headers."""
    rows = [row for row in read_rows(SLUG, f"preflight__{corpus}") if not row.get("error")]
    return rows[-1]["concurrency"] if rows else concurrency({}, corpus)


async def limits() -> tuple[dict[str, str], Call]:
    """The rate-limit headers of one minimal request, and the priced call."""
    client = chat()._async_client  # built by lrr.llm with the study's settings
    start = time.perf_counter()
    raw = await client.messages.with_raw_response.create(
        model=GENERATOR, max_tokens=PREFLIGHT_TOKENS,
        messages=[{"role": "user", "content": PROMPT}])
    seconds = time.perf_counter() - start
    headers = {k.lower(): v for k, v in raw.headers.items()
               if k.lower().startswith("anthropic-ratelimit")}
    used = (await raw.parse()).usage  # the async client parses asynchronously
    read = used.cache_read_input_tokens or 0
    write = used.cache_creation_input_tokens or 0
    call = Call("preflight", GENERATOR, used.input_tokens, read, write, used.output_tokens,
                round(seconds, 4), cost(GENERATOR, used.input_tokens, read, write,
                                        used.output_tokens))
    return headers, call


async def preflight(corpus: str, cap: float) -> dict[str, int]:
    budget = paid.stage_budget(corpus, cap)
    base = run_base(corpus=corpus)

    async def work(_unit: str) -> dict:
        headers, call = await limits()
        return {"corpus": corpus, "headers": headers,
                "concurrency": concurrency(headers, corpus), "calls": [asdict(call)],
                "usd": call.usd} | base

    def failed(_unit: str, error: BaseException, calls: list[Call]) -> dict:
        return {"corpus": corpus} | paid.failure(error, calls) | base

    return await paid.run_units(["preflight"], work, failed,
                                lambda row: append_row(SLUG, f"preflight__{corpus}", row),
                                budget, Estimate(RESERVE), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, choices=("vault-S", "vault-L"))
    parser.add_argument("--max-usd", type=float, required=True,
                        help="the stage cap, counted over every paid file of the corpus")
    args = parser.parse_args()
    paid.refuse_uncommitted()
    paid.require_keys(paid.GENERATOR_KEY)
    counts = asyncio.run(preflight(args.corpus, args.max_usd))
    print(f"preflight {args.corpus}: {counts}, concurrency {concurrency_for(args.corpus)}",
          flush=True)
    if counts["skipped_budget"]:
        raise SystemExit(paid.BUDGET_STOP)
    if counts["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

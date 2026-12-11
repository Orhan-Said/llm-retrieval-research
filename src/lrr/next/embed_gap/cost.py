"""What the header costs at indexing time: embedding a seeded sample of XL chunks with
and without it, interleaved over rounds.

Each round times both variants, in alternating order, with two clocks: the model's
own tokenizer alone, and a whole `lrr.embed.embed` call without the cache, ended by a
device synchronisation so queued GPU work is inside the clock. A round that raises
is kept with its error and counted as failed, never dropped. The share of time spent
tokenising names the limiter from the measurement. Each variant's texts are built once
over the whole corpus and then sampled (building them per sampled row cost an hour and a
half at XL), and the vectors a round is held against come only from a cache file that
was there before the step, so `min_cosine_vs_cache` never compares an embedding with
itself.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from statistics import median
from typing import Any

import numpy as np

from lrr.next.common import same_code
from lrr.next.embed_gap.vectors import min_cosine

VARIANTS = ("P0", "PH")
DEVICE_BOUND = 0.2  # below this tokenize share in every round, the encoder limits
CPU_BOUND = 0.5  # above it in every round, tokenisation limits


def texts_for(docs: Mapping[str, str], chunks: Sequence[Any], picked: Sequence[int],
              texts_of: Callable[[Mapping[str, str], Sequence[Any], str], list[str]]
              ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Every variant's texts over the whole corpus, each built once, and the sampled
    rows of each."""
    full = {rule: texts_of(docs, chunks, rule) for rule in VARIANTS}
    return full, {rule: [full[rule][i] for i in picked] for rule in VARIANTS}


def references(full: Mapping[str, Sequence[str]], picked: Sequence[int],
               cached: Callable[[Sequence[str], str], np.ndarray | None]
               ) -> dict[str, np.ndarray | None]:
    """The cached vectors of the sampled rows per variant; None for a variant whose
    cache file was not there (`cached` returns None for it)."""
    found = {rule: cached(full[rule], rule) for rule in VARIANTS}
    return {rule: None if vectors is None else vectors[list(picked)]
            for rule, vectors in found.items()}


def order_of(round_: int) -> tuple[str, str]:
    return VARIANTS if round_ % 2 == 0 else (VARIANTS[1], VARIANTS[0])


def _load() -> float:
    return round(os.getloadavg()[0], 2)


def cost_rows(texts: Mapping[str, Sequence[str]],
              reference: Mapping[str, np.ndarray | None],
              rounds: int, base: dict, *, encode: Callable[[Sequence[str]], np.ndarray],
              tokenize: Callable[[Sequence[str]], object],
              wordpieces: Callable[[Sequence[str]], int],
              clock: Callable[[], float] = time.perf_counter,
              sync: Callable[[], None] = lambda: None, device: str = "",
              load: Callable[[], float] = _load) -> list[dict]:
    """One row per round and variant, after one untimed warm-up per variant. A variant
    without a cached reference gets no cosine."""
    for variant in VARIANTS:
        encode(texts[variant])
    pieces = {variant: wordpieces(texts[variant]) for variant in VARIANTS}
    rows = []
    for round_ in range(rounds):
        order = order_of(round_)
        for variant in order:
            batch = texts[variant]
            row = {**base, "passage_variant": variant, "round": round_, "order": " ".join(order),
                   "texts": len(batch), "wordpiece_tokens": pieces[variant], "device": device,
                   "load1": load(), "tokenize_s": None, "encode_s": None, "error": None,
                   "min_cosine_vs_cache": None, "reference_cached": reference[variant] is not None}
            start = clock()
            tokenize(batch)
            row["tokenize_s"] = clock() - start
            try:
                start = clock()
                vectors = encode(batch)
                sync()
                row["encode_s"] = clock() - start
                known = reference[variant]
                if known is not None:
                    row["min_cosine_vs_cache"] = min_cosine(vectors, known)
            except Exception as error:  # noqa: BLE001 - the round is kept and counted
                row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
    return rows


def limiter(shares: Sequence[float]) -> str:
    if shares and all(s < DEVICE_BOUND for s in shares):
        return "the encoder's forward pass on the device"
    if shares and all(s > CPU_BOUND for s in shares):
        return "tokenisation on the CPU"
    return "mixed"


def cost_table(rows: list[dict]) -> list[dict]:
    """Median and range per variant, the tokenize share, and the limiter."""
    made = same_code(rows)
    out = []
    for variant in VARIANTS:
        mine = [r for r in rows if r["passage_variant"] == variant]
        good = [r for r in mine if r["error"] is None]
        encode = [r["encode_s"] for r in good]
        shares = [r["tokenize_s"] / r["encode_s"] for r in good]
        tokens = mine[0]["wordpiece_tokens"] if mine else None
        cell = median(encode) if encode else None
        out.append({"size": mine[0].get("size") if mine else None,
                    "passage_variant": variant, "rounds": len(mine),
                    "failed_rounds": len(mine) - len(good),
                    "sample": mine[0]["texts"] if mine else 0, "wordpiece_tokens": tokens,
                    "encode_s": cell, "encode_s_min": min(encode, default=None),
                    "encode_s_max": max(encode, default=None),
                    "tokenize_s": median([r["tokenize_s"] for r in good]) if good else None,
                    "tokenize_share_max": max(shares, default=None), "limiter": limiter(shares),
                    "s_per_1k_tokens": cell / tokens * 1000 if cell and tokens else None,
                    "extrapolated_full_s": (cell * mine[0].get("full_texts", 0) / mine[0]["texts"]
                                            if cell and mine and mine[0].get("full_texts")
                                            else None),
                    "min_cosine_vs_cache": min((r["min_cosine_vs_cache"] for r in good
                                                if r["min_cosine_vs_cache"] is not None),
                                               default=None),
                    "load1_max": max((r["load1"] for r in mine), default=None), **made})
    return out

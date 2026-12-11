"""One measuring loop for every storage benchmark.

Stores are rebuilt `builds` times and queried in `rounds` passes. The order
rotates on every pass, so warm-up, caches and background load fall on all of
them alike, and one extra pass runs first and is thrown away. Every row keeps
the machine's load average, the number of failed or short answers and what the
store says about its own index, so a number can be traced back to what was
actually measured.

Every build starts from an empty store (`fresh`). Its size and what it reports
about itself are read twice: right after build() returns, before any query, and
again after the quality checks once the store has settled, so a store that keeps
rewriting its files after loading shows both states. The latency rounds run after
all builds and so time the last build only. The search settings of a store rotate
with the rounds like the stores do, so no setting always runs first.

Every row names the code that wrote it (`commit`, `code`) and the row layout
(`format`), so the summary can refuse a file from older code instead of mixing it in.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lrr.retrieval.provenance import versions

FORMAT = 2  # raise when rows change in a way the summary must not read as the old ones

Judge = Callable[[str, int, list], float | None]  # (variant, query number, rows)


def rotate(items: list, by: int) -> list:
    if not items:
        return []
    by %= len(items)
    return items[by:] + items[:by]


def query_pass(store: Any, variant: str, queries: Sequence, k: int, judge: Judge,
               expect: int | None, task: Judge | None = None) -> dict:
    """One pass over every query: latency in ms, quality, and how many went wrong.
    `task`, when given, is a second score: what the answer is worth to the job the
    store is used for, as opposed to how close it is to the exact answer.

    A query that raises has no latency, but it scores as an answer that found
    nothing wherever the judge would score that query, so a store that fails on
    hard queries cannot look better for it. `errors` counts it."""
    latencies: list[float] = []
    quality: list[float] = []
    worth: list[float] = []
    errors = 0
    failures: dict[str, int] = {}
    if len(queries):
        store.use_variant(variant, queries[0], k)
    for i, query in enumerate(queries):
        start = time.perf_counter()
        try:
            rows = store.search(query, k, variant)
        except Exception as error:  # noqa: BLE001 - any failure of any store is counted
            errors += 1
            failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1
            if judge(variant, i, []) is not None:
                quality.append(0.0)
            if task is not None and task(variant, i, []) is not None:
                worth.append(0.0)
            continue
        latencies.append((time.perf_counter() - start) * 1000)
        errors += expect is not None and len(rows) != expect
        judged = judge(variant, i, rows)
        if judged is not None:
            quality.append(judged)
        valued = task(variant, i, rows) if task else None
        if valued is not None:
            worth.append(valued)
    return {"latencies_ms": [round(v, 4) for v in latencies],
            "quality": float(np.mean(quality)) if quality else None,
            "min_quality": float(np.min(quality)) if quality else None,
            "task_quality": float(np.mean(worth)) if worth else None,
            "errors": errors, "failures": failures}


def load1() -> float:
    return round(os.getloadavg()[0], 2)


def floor_pass(store: Any, calls: int = 200) -> list[float]:
    """Round trip of a request that does no work: the part latency cannot go below."""
    times: list[float] = []
    for _ in range(calls):
        start = time.perf_counter()
        store.floor()
        times.append((time.perf_counter() - start) * 1000)
    return [round(v, 4) for v in times]


def run(path: Path, base: dict, stores: list, build_input: Any, queries: Sequence, k: int,
        judge: Judge, builds: int, rounds: int, expect: int | None = None,
        task: Judge | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    label = f"{base.get('size', '')} {path.stem.split('__')[0]}"
    stamped = {**base, **versions(), "format": FORMAT}
    with path.open("w", encoding="utf-8") as out:
        def emit(row: dict) -> None:
            out.write(json.dumps({**stamped, **row, "load1": load1()}) + "\n")
            out.flush()

        for repeat in range(builds):
            for store in rotate(stores, repeat):
                store.fresh()
                store.drop()
                # The row's own load1 is read minutes later, after the checks and the
                # settling, so it cannot show load that overlapped the build itself.
                before = load1()
                start = time.perf_counter()
                phases = dict(store.build(build_input))
                seconds = time.perf_counter() - start - phases.pop("settle_s", 0.0)
                first = {"info_first": store.info(), "bytes_first": store.size_bytes()}
                checks = {v: query_pass(store, v, queries, k, judge, expect, task)
                          for v in store.variants}
                settled = store.settle()
                emit({"kind": "build", "store": store.name, "repeat": repeat,
                      "build_s": round(seconds, 4), "load1_before": before,
                      "phases": {name: round(v, 4) for name, v in phases.items()}, **first,
                      "bytes": {**store.size_bytes(), **settled}, "info": store.info(),
                      "quality": {v: c["quality"] for v, c in checks.items()},
                      "task_quality": {v: c["task_quality"] for v, c in checks.items()},
                      "errors": {v: c["errors"] for v, c in checks.items()}})
                shown = [None if c["quality"] is None else round(c["quality"], 3)
                         for c in checks.values()]
                print(f"{label} build {repeat} {store.name:14} {seconds:8.2f}s "
                      f"quality {shown} errors {[c['errors'] for c in checks.values()]}",
                      flush=True)

        for round_ in range(rounds + 1):  # pass 0 warms every store up and is not kept
            for store in rotate(stores, round_):
                for variant in rotate(list(store.variants), round_):
                    result = query_pass(store, variant, queries, k, judge, expect, task)
                    if round_:
                        emit({"kind": "latency", "store": store.name, "variant": variant,
                              "round": round_, **result})
                if round_ and hasattr(store, "floor"):
                    emit({"kind": "floor", "store": store.name, "round": round_,
                          "latencies_ms": floor_pass(store)})
            print(f"{label} round {round_} done", flush=True)
    return path

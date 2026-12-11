"""The measuring loop of the timed passes, and how busy the machine was.

It is `lrr.bench.harness.run` with one addition: every build, round and floor row
records, as it starts, the one-minute load average and the share of the machine's CPU
time that other processes used over a short window (`cpu_other`). The other containers
stay up during the timed runs, so a reader sees the noise beside each number. Rows keep
the harness layout (format 2), so `lrr.bench.summary.summarise_file` reads them
unchanged. Passes, rotation and the discarded warm-up pass are the harness's own
functions, and a test runs both loops on one fake store and compares their rows. Two
differences are deliberate: no `expect` (no store here knows how many rows a query must
return), and `versions()` is not stamped again as the file opens, so the rows keep the
code of `base`, taken once as the pass starts, like every other file of the follow-up.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import psutil

from lrr.bench.harness import FORMAT, Judge, floor_pass, load1, query_pass, rotate
from lrr.next import common
from lrr.next.pg_bm25.settings import NOISE_WINDOW_S


def cpu_other(window_s: float = NOISE_WINDOW_S) -> float:
    """Share of all cores' time that processes other than this one used over the
    window (0 to 1). The Docker VM's work counts as other: before a pass no query of
    this run is in flight, so what it does then is not ours."""
    me = psutil.Process(os.getpid())
    total0, own0, start = psutil.cpu_times(), me.cpu_times(), time.monotonic()
    time.sleep(window_s)
    total1, own1, elapsed = psutil.cpu_times(), me.cpu_times(), time.monotonic() - start
    busy = (sum(total1) - total1.idle) - (sum(total0) - total0.idle)
    own = (own1.user + own1.system) - (own0.user + own0.system)
    cores = psutil.cpu_count() or 1
    return round(max(0.0, busy - own) / (elapsed * cores), 4)


def noise(sample: Callable[[], float] = cpu_other) -> dict[str, float]:
    return {"load1": load1(), "cpu_other": sample()}


def run_timed(path: Path, base: dict, stores: list, build_input: Any, queries: Sequence,
              k: int, judge: Judge, builds: int, rounds: int, task: Judge | None = None,
              sample: Callable[[], float] = cpu_other) -> Path:
    """Builds, then interleaved rounds (the first discarded), then each store's state
    after the rounds. `base` comes from `common.run_base()`, taken once."""
    common.refuse_dirty(path.name, [base], path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label = f"{base.get('size', '')} {path.stem.split('__')[0]}"
    with path.open("w", encoding="utf-8") as out:
        def emit(row: dict, at: dict) -> None:
            out.write(json.dumps({**base, "format": FORMAT, **row, **at}) + "\n")
            out.flush()

        for repeat in range(builds):
            for store in rotate(stores, repeat):
                store.fresh()
                store.drop()
                before = noise(sample)
                start = time.perf_counter()
                phases = dict(store.build(build_input))
                seconds = time.perf_counter() - start - phases.pop("settle_s", 0.0)
                first = {"info_first": store.info(), "bytes_first": store.size_bytes()}
                checks = {v: query_pass(store, v, queries, k, judge, None, task)
                          for v in store.variants}
                settled = store.settle()
                emit({"kind": "build", "store": store.name, "repeat": repeat,
                      "build_s": round(seconds, 4), "load1_before": before["load1"],
                      "cpu_other_before": before["cpu_other"],
                      "phases": {name: round(v, 4) for name, v in phases.items()}, **first,
                      "bytes": {**store.size_bytes(), **settled}, "info": store.info(),
                      "quality": {v: c["quality"] for v, c in checks.items()},
                      "task_quality": {v: c["task_quality"] for v, c in checks.items()},
                      "errors": {v: c["errors"] for v, c in checks.items()}},
                     {"load1": load1(), "cpu_other": before["cpu_other"]})
                print(f"{label} build {repeat} {store.name:26} {seconds:8.2f}s errors "
                      f"{[c['errors'] for c in checks.values()]}", flush=True)

        for round_ in range(rounds + 1):  # pass 0 warms every store up and is not kept
            for store in rotate(stores, round_):
                for variant in rotate(list(store.variants), round_):
                    at = noise(sample)
                    result = query_pass(store, variant, queries, k, judge, None, task)
                    if round_:
                        emit({"kind": "latency", "store": store.name, "variant": variant,
                              "round": round_, "queries": len(queries), **result}, at)
                if round_ and hasattr(store, "floor"):
                    at = noise(sample)
                    emit({"kind": "floor", "store": store.name, "round": round_,
                          "latencies_ms": floor_pass(store)}, at)
            print(f"{label} round {round_} done", flush=True)

        for store in stores:
            emit({"kind": "after_rounds", "store": store.name, "info": store.info()},
                 noise(sample))
    return path

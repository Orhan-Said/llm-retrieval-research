"""The load generator of the concurrency benchmark: the worker bundle, closed-loop
clients, the thread and process kinds, and the merge of their results.

A client sends one query, waits for the answer, records the ids and the latency and
sends the next, with no pause. Answers are scored after the window from the recorded
ids, so scoring is not generator work. Process clients are separate interpreters
started with `python -m lrr.next.store_ops.worker`, not multiprocessing's spawn,
because spawn re-imports the parent's main module and with it torch (about 4 s and
400 MB per process). Nothing here imports `lrr.bench.data`, `lrr.embed` or
`lrr.corpus`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lrr.next.store_ops.lance_store import MetaLance
from lrr.next.store_ops.local_stores import MaskedNumpy, MetaSqliteVec
from lrr.next.store_ops.pg_store import MetaPgvector
from lrr.next.store_ops.qdrant_store import MetaQdrant
from lrr.next.store_ops.settings import BLAS_THREADS, P95_MIN_N, P99_MIN_N, K

Search = Callable[[np.ndarray], list[int]]
Clock = Callable[[], float]


@dataclass(frozen=True)
class Bundle:
    queries: np.ndarray
    vectors: np.ndarray  # every row's vector by id, memory-mapped
    update: np.ndarray  # the write plan's update, for the mixed writer
    update_from: np.ndarray
    k: int


def open_bundle(path: Path) -> Bundle:
    settings = json.loads((path / "settings.json").read_text())
    return Bundle(queries=np.load(path / "queries.npy"),
                  vectors=np.load(path / "vectors.npy", mmap_mode="r"),
                  update=np.load(path / "update.npy"), update_from=np.load(path / "update_from.npy"),
                  k=int(settings["k"]))


def open_store(spec: dict):
    """A reader of an existing store, from the `spec()` of the store that built it."""
    kind = spec["kind"]
    variants = tuple(spec["variants"])
    if kind == "numpy":
        store = MaskedNumpy(Path(spec["root"]), spec["obj"], variants)
    elif kind == "sqlite":
        store = MetaSqliteVec(Path(spec["root"]), spec["obj"], spec["partition"], spec["wal"],
                              variants)
    elif kind == "lance":
        store = MetaLance(Path(spec["root"]), spec["obj"], spec["indexed"], spec["scalar"],
                          spec["consistency_s"], variants)
    elif kind == "qdrant":
        store = MetaQdrant(spec["collection"], spec["payload_index"],
                           spec["full_scan_threshold"], variants)
    elif kind == "pg":
        store = MetaPgvector(spec["table"], spec["indexed"], spec["btree"], variants)
    else:
        raise ValueError(f"unknown store kind {kind!r}")
    store.attach()
    return store


def target_search(target: dict, k: int) -> Search:
    """The search one client runs: a store's, or a calibration target's. `null`
    returns a fixed answer and does no I/O; `floor` makes the cheapest request a server
    store can answer (as the published floor())."""
    kind = target["kind"]
    if kind == "null":
        fixed = list(range(k))
        return lambda _vector: fixed
    store = open_store(target["store"])
    if kind == "floor":
        if not isinstance(store, MetaQdrant | MetaPgvector):
            raise ValueError(f"{store.name} is not a server store and has no floor request")
        server = store

        def floor(_vector: np.ndarray) -> list[int]:
            server.floor()
            return []
        return floor
    variant = target["variant"]
    return lambda vector: store.search(vector, k, variant, None)


def client_share(min_n: int, clients: int) -> int:
    """The answers each client must reach so that the cell reaches `min_n`: the
    minimum count is a cell's (design, MIN_QUERIES), not every client's, or a slow store
    hits the time cap at every client count."""
    return math.ceil(min_n / clients)


def client_loop(search: Search, queries: np.ndarray, offset: int, start: float,
                warmup_s: float, min_s: float, min_n: int, max_s: float,
                clock: Clock = time.perf_counter, record: bool = True,
                stamp: Clock = time.time) -> dict:
    """Warm up until `warmup_s` after `start`, then measure until both `min_s` and
    `min_n` are reached, or `max_s` has passed. Client i starts at question `offset`
    and cycles through the questions. Without `record` only the count is kept: the
    null target answers about a million times a second, and its latencies and ids
    would fill hundreds of megabytes while only its rate is used. A failed warm-up
    query is counted in `warmup_errors`, so one transient error does not end the
    worker. `begin_epoch` and `end_epoch` mark the measured window on `stamp`, the
    wall clock every process of the machine shares, for the mixed writer's rate."""
    position = offset
    errors, failures = 0, {}
    warmup = warmup_errors = 0
    while clock() - start < warmup_s:
        try:
            search(queries[position % len(queries)])
        except Exception:  # noqa: BLE001 - counted in warmup_errors
            warmup_errors += 1
        position += 1
        warmup += 1
    latencies: list[float] = []
    ids: list[list[int]] = []
    index: list[int] = []
    begin_epoch = stamp()
    begin = clock()
    count = 0
    while True:
        elapsed = clock() - begin
        if (count >= min_n and elapsed >= min_s) or elapsed >= max_s:
            break
        question = position % len(queries)
        before = clock()
        try:
            rows = search(queries[question])
        except Exception as error:  # noqa: BLE001 - every failure of every store is counted
            errors += 1
            failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1
            rows = None
        if record:
            if rows is not None:
                latencies.append((clock() - before) * 1000)
            ids.append(rows or [])
            index.append(question)
        position += 1
        count += 1
    measured = clock() - begin
    return {"queries": count, "warmup_queries": warmup, "warmup_errors": warmup_errors,
            "latencies_ms": latencies, "ids": ids, "query_index": index,
            "measure_s": measured, "begin_epoch": begin_epoch, "end_epoch": stamp(),
            "errors": errors, "failures": failures}


def percentile(values: list[float], q: float, least: int) -> float | None:
    return float(np.quantile(values, q)) if len(values) >= least else None


def merge(clients: list[dict]) -> dict:
    """Throughput is the sum of each client's answers per measured second; the
    percentiles pool every latency and are left empty below their counts."""
    latencies = [v for c in clients for v in c["latencies_ms"]]
    failures: dict[str, int] = {}
    for c in clients:
        for name, count in c["failures"].items():
            failures[name] = failures.get(name, 0) + count
    return {"qps": sum(c["queries"] / c["measure_s"] for c in clients if c["measure_s"] > 0),
            "queries": sum(c["queries"] for c in clients), "n": len(latencies),
            "p50_ms": percentile(latencies, 0.5, 1), "p95_ms": percentile(latencies, 0.95, P95_MIN_N),
            "p99_ms": percentile(latencies, 0.99, P99_MIN_N),
            "max_ms": max(latencies) if latencies else None,
            "errors": sum(c["errors"] for c in clients), "failures": failures,
            "warmup_errors": sum(c.get("warmup_errors", 0) for c in clients),
            "measure_s": max((c["measure_s"] for c in clients), default=0.0)}


class ThreadClients:
    """N threads in this process, each with its own handle (`shared` gives them one,
    for the sweep that shows what sharing costs)."""

    def __init__(self, target: dict, n: int, queries: np.ndarray, k: int = K,
                 shared: bool = False) -> None:
        self.target, self.n, self.queries, self.k, self.shared = target, n, queries, k, shared

    def run(self, warmup_s: float, min_s: float, min_n: int, max_s: float) -> dict:
        min_n = client_share(min_n, self.n)
        one = target_search(self.target, self.k) if self.shared else None
        starts: list[float] = []
        gate = threading.Barrier(self.n, action=lambda: starts.append(time.perf_counter()))
        results: list[dict] = [{} for _ in range(self.n)]
        errors: list[BaseException] = []

        def body(i: int) -> None:
            try:
                search = one or target_search(self.target, self.k)
                gate.wait()
                results[i] = client_loop(search, self.queries, i * len(self.queries) // self.n,
                                         starts[0], warmup_s, min_s, min_n, max_s,
                                         record=self.target["kind"] != "null")
            except BaseException as error:  # noqa: BLE001 - re-raised in the caller below
                errors.append(error)
                gate.abort()

        cpu, wall = time.process_time(), time.perf_counter()
        threads = [threading.Thread(target=body, args=(i,)) for i in range(self.n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        wall = time.perf_counter() - wall
        return {"clients": results, "client_cores": (time.process_time() - cpu) / wall,
                "rss_mb": None}


def worker_env(blas_threads: str | None) -> dict[str, str]:
    env = {**os.environ}
    if blas_threads is not None:
        env["VECLIB_MAXIMUM_THREADS"] = blas_threads
    return env


class ProcessClients:
    """N worker processes, each with its own handle, started before timing."""

    def __init__(self, target: dict, n: int, bundle: Path,
                 blas_threads: str | None = BLAS_THREADS) -> None:
        self.target, self.n, self.bundle, self.blas = target, n, bundle, blas_threads
        self.workers: list[subprocess.Popen] = []

    def start(self, mode: str = "client", extra: dict | None = None) -> None:
        for i in range(self.n):
            worker = subprocess.Popen(
                [sys.executable, "-m", "lrr.next.store_ops.worker", mode],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                env=worker_env(self.blas))
            assert worker.stdin is not None
            worker.stdin.write(json.dumps({"target": self.target, "bundle": str(self.bundle),
                                           "client": i, "clients": self.n, **(extra or {})})
                               + "\n")
            worker.stdin.flush()
            self.workers.append(worker)
        for worker in self.workers:
            ready = self._line(worker)
            if ready != {"ready": True}:
                raise RuntimeError(f"worker did not start: {ready}")

    @staticmethod
    def _line(worker: subprocess.Popen) -> dict:
        assert worker.stdout is not None
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f"worker exited with {worker.wait()}")
        return json.loads(line)

    def send(self, payload: dict) -> None:
        """One line to every worker: the window settings, or the writer's stop."""
        line = json.dumps(payload) + "\n"
        for worker in self.workers:
            assert worker.stdin is not None
            worker.stdin.write(line)
            worker.stdin.flush()

    def collect(self) -> list[dict]:
        return [self._line(worker) for worker in self.workers]

    def run(self, warmup_s: float, min_s: float, min_n: int, max_s: float) -> dict:
        self.send({"warmup_s": warmup_s, "min_s": min_s,
                   "min_n": client_share(min_n, self.n), "max_s": max_s})
        results = self.collect()
        self.close()
        return {"clients": results,
                "client_cores": sum(r["cpu_s"] / r["wall_s"] for r in results),
                "rss_mb": max(r["rss_mb"] for r in results)}

    def close(self) -> None:
        for worker in self.workers:
            if worker.stdin is not None and not worker.stdin.closed:
                worker.stdin.close()
            if worker.wait(timeout=60) != 0:
                raise RuntimeError(f"worker exited with {worker.returncode}")
        self.workers = []

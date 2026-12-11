"""One measured cell of the concurrency benchmark: the clients of one kind and count
against one target, with the machine measured around the window, the answers scored
after it, and the numbers the limiter rule reads.

The client CPU of process workers comes from the workers themselves (they exit before
the after-sample, so the host's process table no longer holds them); the VM's share
and the host's busy cores come from `resources.host_sample`, and other work is what
is left.
"""

from __future__ import annotations

import os
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

from lrr.next.store_ops.load import ProcessClients, ThreadClients, client_share, merge
from lrr.next.store_ops.meta import Truth, filtered_recall
from lrr.next.store_ops.resources import (
    MemorySampler,
    cgroup_counters,
    host_sample,
    host_split,
    limiter,
    machine_load,
)
from lrr.next.store_ops.settings import EXACT_STORES, PG_CONTAINER, QDRANT_CONTAINER, K

CONTAINER = {"qdrant": QDRANT_CONTAINER, "pgvector": PG_CONTAINER,
             "pgvector-hnsw": PG_CONTAINER}
STALLS = ("cpu", "memory", "io")


@dataclass(frozen=True)
class Window:
    warmup_s: float
    min_s: float
    min_n: int
    max_s: float


@dataclass(frozen=True)
class Machine:
    """What every cell of a run shares: the containers to read, the VM, the copy
    bandwidth, the exact answers and the vectors to score with."""

    containers: tuple[str, ...]
    vm: dict
    copy_gbps: float
    host_cores: int
    queries: np.ndarray
    vectors: np.ndarray
    truth: Truth
    bundle: Path


def all_counters(names: tuple[str, ...]) -> dict[str, dict[str, int]]:
    return {name: cgroup_counters(name) for name in names}


def score(clients: list[dict], machine: Machine) -> float | None:
    """Mean recall of every answer recorded in the window, against the exact answer."""
    everything = np.ones(len(machine.vectors), dtype=bool)
    values = [filtered_recall(machine.vectors, machine.queries[q], rows,
                              float(machine.truth.kth[q]), everything)[0]
              for c in clients for q, rows in zip(c["query_index"], c["ids"], strict=True)]
    return float(np.mean(values)) if values else None


def _stalls(before: dict[str, int], after: dict[str, int], wall: float) -> dict[str, float]:
    return {f"{name}_stall": (after[f"{name}_stall_usec"] - before[f"{name}_stall_usec"])
            / 1e6 / wall for name in STALLS if f"{name}_stall_usec" in after}


def run_clients(target: dict, kind: str, n: int, window: Window, machine: Machine,
                blas: str | None, shared: bool = False) -> dict:
    """Start the clients, then measure the machine around their window only."""
    if kind == "process":
        clients: ProcessClients | ThreadClients = ProcessClients(target, n, machine.bundle,
                                                                 blas)
        clients.start()
    else:
        clients = ThreadClients(target, n, machine.queries, K, shared)
    store = target.get("store_name")
    container = CONTAINER.get(store or "")
    load_start = machine_load()["load1"]
    counters = all_counters(machine.containers)
    host = host_sample({os.getpid()})
    with ExitStack() as stack:
        sampler = stack.enter_context(MemorySampler(container)) if container else None
        started = time.perf_counter()
        result = clients.run(window.warmup_s, window.min_s, window.min_n, window.max_s)
        wall = time.perf_counter() - started
    split = host_split(host, host_sample({os.getpid()}))
    after = all_counters(machine.containers)
    merged = merge(result["clients"])
    used = {name: (after[name]["usage_usec"] - counters[name]["usage_usec"]) / 1e6 / wall
            for name in machine.containers}
    client_cores = result["client_cores"]
    return {**merged, "clients": n, "client_kind": kind,
            "blas_threads": blas if kind == "process" else None, "shared_handle": shared,
            "client_cores": client_cores, "rss_mb": result["rss_mb"],
            "client_cpu_ms_per_query": client_cores * wall * 1000 / merged["queries"]
            if merged["queries"] else None,
            "host_busy_cores": split["host_busy_cores"], "vm_cores": split["vm_cores"],
            "other_cores": split["host_busy_cores"] - client_cores - split["vm_cores"],
            "unreadable_processes": split["unreadable_processes"],
            "container_cores": used, "containers_cores": sum(used.values()),
            **(_stalls(counters[container], after[container], wall) if container else {}),
            "anon_max_bytes": sampler.anon_max if sampler is not None else None,
            "recall": score(result["clients"], machine) if target["kind"] == "store" else None,
            "extra": [{k: c[k] for k in ("probes", "updates_seen") if k in c}
                      for c in result["clients"]],
            "load1_start": load_start, "load1_end": machine_load()["load1"],
            "wall_s": wall}


def writer_rate(commits: list[list[float]], readers: list[dict]) -> dict:
    """Rows the writer committed while every reader was measuring, per second of that
    window: from the latest reader's start to the earliest reader's end. The stamps are
    wall-clock seconds, the one clock the writer and reader processes share."""
    begin = max(r["begin_epoch"] for r in readers)
    end = min(r["end_epoch"] for r in readers)
    span = end - begin
    rows = sum(int(n) for t, n in commits if begin <= t <= end)
    return {"writer_rows": rows, "writer_window_s": span,
            "writer_rows_per_s": rows / span if span > 0 else None}


def mixed_cell(writer_target: dict, reader_target: dict, readers: int, window: Window,
               machine: Machine, blas: str | None) -> dict:
    """One writer process and `readers` reader processes. The writer starts first and
    writes until every reader has finished; its rate counts only the rows committed
    while all readers measured. `recall_vs_unwritten` scores the readers' answers
    against the vectors before any write, which the writer keeps changing, so it is
    not a recall of the store's current contents and no table reads it."""
    writer = ProcessClients(writer_target, 1, machine.bundle, blas)
    writer.start("writer")
    reading = ProcessClients(reader_target, readers, machine.bundle, blas)
    reading.start("mixed")
    writer.send({"warmup_s": window.warmup_s, "min_s": window.min_s,
                 "min_n": client_share(window.min_n, readers), "max_s": window.max_s})
    try:
        result = reading.run(window.warmup_s, window.min_s, window.min_n, window.max_s)
    finally:
        writer.send({"stop": True})
        [out] = writer.collect()
        writer.close()
    merged = merge(result["clients"])
    return {**merged, "readers": readers, "client_kind": "process",
            **writer_rate(out["commits"], result["clients"]),
            "writer_rows_total": out["rows_written"], "writer_wall_s": out["wall_s"],
            "writer_errors": out["errors"], "writer_failures": out["failures"],
            "updates_seen": sum(c.get("updates_seen", 0) for c in result["clients"]),
            "probes": sum(c.get("probes", 0) for c in result["clients"]),
            "recall_vs_unwritten": score(result["clients"], machine),
            "client_cores": result["client_cores"], "load1_end": machine_load()["load1"]}


def label(cell: dict, machine: Machine, rows: int, dim: int) -> dict:
    """The bytes an exact store scanned per second and the limiter with its numbers."""
    scanned = (cell["qps"] * rows * dim * 4 if cell["store"] in EXACT_STORES
               and cell.get("variant") != "floor" else None)
    full = {**cell, "bytes_scanned_per_s": scanned, "copy_gbps": machine.copy_gbps,
            "host_cores": machine.host_cores}
    name, numbers = limiter(full, machine.vm)
    return {**full, "limiter": name, "limiter_numbers": numbers}


def host_cores() -> int:
    count = psutil.cpu_count()
    if count is None:
        raise RuntimeError("psutil cannot count this machine's cores")
    return count

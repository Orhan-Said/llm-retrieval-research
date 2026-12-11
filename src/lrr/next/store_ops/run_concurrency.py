"""Benchmark 3: closed-loop clients against every store at 1 to 16 clients, threads and
processes, with the load generator, the round trip and the machine measured beside
each cell, and a writer beside readers in the mixed cells.

    python -m lrr.next.store_ops.run_concurrency --size XL --rounds 5 --replace

Needs a quiet machine: before each round a gate waits until other work stayed below
its limits for 30 s. `--busy` skips the wait, writes concurrency_busy__<size>.jsonl,
and stamps every row `quiet: false` with the outside load measured over the round;
the summary keeps those rows in their own tables, never reportable. `--smoke` makes
the windows and client counts small, for a trial.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from lrr.bench.harness import rotate
from lrr.next.common import append_row, raw_path, run_base
from lrr.next.store_ops import guard
from lrr.next.store_ops.cells import (
    Machine,
    Window,
    all_counters,
    host_cores,
    label,
    mixed_cell,
    run_clients,
)
from lrr.next.store_ops.inputs import load_inputs, write_bundle
from lrr.next.store_ops.lance_store import MetaLance
from lrr.next.store_ops.local_stores import MaskedNumpy, MetaSqliteVec
from lrr.next.store_ops.meta import filtered_truth
from lrr.next.store_ops.pg_store import MetaPgvector
from lrr.next.store_ops.qdrant_store import MetaQdrant
from lrr.next.store_ops.resources import (
    container_limits,
    containers,
    copy_bandwidth,
    docker_vm,
    host_sample,
    host_split,
    quiet_gate,
)
from lrr.next.store_ops.settings import (
    BLAS_THREADS,
    CLIENTS_PROCESS,
    CLIENTS_THREAD,
    CONC_ROUNDS,
    GATE_CONTAINER_CORES,
    GATE_OTHER_CORES,
    GATE_POLL_S,
    GATE_TIMEOUT_S,
    GATE_WATCH_S,
    LOAD_SEED,
    MAX_MEASURE_S,
    MAX_ROUND_ATTEMPTS,
    MEASURE_MIN_S,
    MIN_QUERIES,
    MIXED_READERS,
    PG_CONTAINER,
    QDRANT_CONTAINER,
    SEED,
    SERVER_STORES,
    SLUG,
    STORE_ROOT,
    WARMUP_S,
    K,
)
from lrr.next.store_ops.writes import plan_writes

FORMAT = 1
FULL = Window(WARMUP_S, MEASURE_MIN_S, MIN_QUERIES, MAX_MEASURE_S)
SMOKE = Window(0.2, 1.0, 20, 3.0)  # a trial: every path runs, no number means anything
SMOKE_COUNTS: tuple[int, ...] = (1, 2)
SMOKE_COPY_GIB = 0.25
BUSY_SAMPLE_S = 5.0  # how long the outside load is measured before a --busy round
# The widest published setting of each approximate index, at 1 and 16 processes.
SWEEPS = (("pgvector-hnsw", "strict-ef1000"), ("qdrant", "ef1024"),
          ("lancedb-hnsw", "ef400-refine10"))


def targets(root: Path) -> dict[str, tuple[Any, str]]:
    """The read-only targets of a round and the variant each serves, by store name."""
    return {
        "numpy": (MaskedNumpy(root, "ops_conc_numpy"), "masked"),
        "sqlite-vec": (MetaSqliteVec(root, "ops_conc_sqlite", partition=False), "meta"),
        "lancedb": (MetaLance(root, "ops_conc_flat", False, False), "prefilter"),
        "lancedb-hnsw": (MetaLance(root, "ops_conc_hnsw_lance", True, False,
                                   variants=("ef15", "ef400-refine10")), "ef15"),
        "qdrant": (MetaQdrant("ops_conc_qdrant", False, variants=("default", "ef1024")),
                   "default"),
        "pgvector": (MetaPgvector("ops_conc_seq", False, False, variants=("seq",)), "seq"),
        "pgvector-hnsw": (MetaPgvector("ops_conc_hnsw", True, False,
                                       variants=("strict", "strict-ef1000")), "strict"),
    }


def mixed_targets(root: Path) -> list[tuple[dict, Any, dict]]:
    """(row fields, the copy the writer changes, overrides of the readers' spec)."""
    return [
        ({"store": "sqlite-vec", "journal": "delete", "variant": "meta"},
         MetaSqliteVec(root, "ops_mixed_sqlite", partition=False), {}),
        ({"store": "sqlite-vec", "journal": "wal", "variant": "meta"},
         MetaSqliteVec(root, "ops_mixed_sqlite_wal", partition=False, wal=True), {}),
        ({"store": "lancedb-hnsw", "consistency": "0", "variant": "ef15"},
         MetaLance(root, "ops_mixed_hnsw_lance", True, False), {"consistency_s": 0.0}),
        ({"store": "lancedb-hnsw", "consistency": "default", "variant": "ef15", "sweep": True},
         MetaLance(root, "ops_mixed_hnsw_lance_default", True, False), {}),
        ({"store": "qdrant", "variant": "default"},
         MetaQdrant("ops_mixed_qdrant", False, variants=("default",)), {}),
        ({"store": "pgvector-hnsw", "variant": "strict"},
         MetaPgvector("ops_mixed_hnsw", True, False, variants=("strict",)), {}),
    ]


def build(store, inputs) -> None:
    store.fresh()
    store.drop()
    order = inputs.order
    store.build(order, inputs.data.vectors[order], inputs.meta.take(order))
    if isinstance(store, MetaQdrant):
        store.settle()


def gate_sample(names: tuple[str, ...]):
    """Each call returns the load since the previous call."""
    state = {"host": host_sample(set()), "groups": all_counters(names)}

    def sample() -> dict:
        host, groups = host_sample(set()), all_counters(names)
        split = host_split(state["host"], host)
        wall = host["at"] - state["host"]["at"]
        used = sum(groups[n]["usage_usec"] - state["groups"][n]["usage_usec"]
                   for n in names) / 1e6 / wall
        state.update(host=host, groups=groups)
        return {"other_cores": split["host_busy_cores"] - split["vm_cores"],
                "container_cores": used, "host_busy_cores": split["host_busy_cores"],
                "vm_cores": split["vm_cores"]}
    return sample


def wait_or_measure(busy: bool, names: tuple[str, ...]) -> dict:
    """The gate's outcome, prefixed so it cannot overwrite a cell's own measurements.
    With --busy the outside load is measured over a few seconds and nothing waits."""
    sample = gate_sample(names)
    if busy:
        time.sleep(BUSY_SAMPLE_S)
        return {"quiet": False, "skipped": False,
                **{f"outside_{k}": v for k, v in sample().items()}}
    gate = quiet_gate(sample, time.perf_counter, time.sleep, GATE_WATCH_S, GATE_POLL_S,
                      GATE_TIMEOUT_S, GATE_OTHER_CORES, GATE_CONTAINER_CORES)
    return {"quiet": gate["passed"], "skipped": gate["skipped"],
            **{f"gate_{k}": v for k, v in gate.items() if k not in ("passed", "skipped")}}


class Round:
    """The cells of one round, with the null and floor rates the ratios divide by."""

    def __init__(self, machine: Machine, window: Window, counts: dict[str, tuple[int, ...]],
                 inputs, emit, gate: dict, number: int) -> None:
        self.machine, self.window, self.counts = machine, window, counts
        self.inputs, self.emit, self.gate, self.number = inputs, emit, gate, number
        self.rates: dict[tuple, float] = {}

    def cell(self, target: dict, store: str, variant: str, kind: str, n: int,
             blas: str | None = BLAS_THREADS, shared: bool = False,
             sweep: str | None = None) -> None:
        measured = run_clients({**target, "store_name": store}, kind, n, self.window,
                               self.machine, blas, shared)
        qps = measured["qps"]
        self.rates[(store, variant, kind, n, sweep)] = qps
        null = self.rates.get(("null", "null", kind, n, None))
        floor = self.rates.get((store, "floor", kind, n, None))
        process = self.rates.get((store, variant, "process", n, sweep))
        row = {"kind": "cell", "round": self.number, "store": store, "variant": variant,
               "sweep": sweep, **measured,
               "generator_ratio": qps / null if null and target["kind"] == "store" else None,
               "rpc_ratio": qps / floor if floor and target["kind"] == "store" else None,
               "thread_over_process": qps / process if kind == "thread" and process else None,
               **self.gate}
        vectors = self.inputs.data.vectors
        self.emit(label(row, self.machine, len(vectors), int(vectors.shape[1])))

    def calibrate(self, made: dict) -> None:
        for kind, counts in self.counts.items():
            for n in counts:
                self.cell({"kind": "null"}, "null", "null", kind, n)
                for name in sorted(SERVER_STORES & set(made)):
                    self.cell({"kind": "floor", "store": made[name][0].spec()}, name, "floor",
                              kind, n)

    def stores(self, made: dict) -> None:
        for name in rotate(sorted(made), self.number):
            store, variant = made[name]
            target = {"kind": "store", "store": store.spec(), "variant": variant}
            for kind in ("process", "thread"):  # process first: the thread ratio needs it
                for n in self.counts[kind]:
                    self.cell(target, name, variant, kind, n)

    def sweeps(self, made: dict) -> None:
        ends = (min(self.counts["process"]), max(self.counts["process"]))
        for name, variant in SWEEPS:
            if name in made:
                target = {"kind": "store", "store": made[name][0].spec(), "variant": variant}
                for n in ends:
                    self.cell(target, name, variant, "process", n, sweep="widest")
        if "qdrant" in made:
            store, variant = made["qdrant"]
            self.cell({"kind": "store", "store": store.spec(), "variant": variant}, "qdrant",
                      variant, "thread", max(self.counts["thread"]), shared=True,
                      sweep="shared client")
        if "numpy" in made:
            store, variant = made["numpy"]
            self.cell({"kind": "store", "store": store.spec(), "variant": variant}, "numpy",
                      variant, "process", ends[1], blas=None, sweep="default BLAS")

    def mixed(self, root: Path, readers: tuple[int, ...], only: list[str] | None) -> set[str]:
        names = set()
        for fields, store, overrides in mixed_targets(root):
            if only and fields["store"] not in only:
                continue
            names.add(store.obj)
            for n in readers:
                build(store, self.inputs)  # every cell starts from the same rows
                writer = {"kind": "store", "store": store.spec(), "variant": fields["variant"]}
                reader = {**writer, "store": {**store.spec(), **overrides}}
                measured = mixed_cell(writer, reader, n, self.window, self.machine,
                                      BLAS_THREADS)
                self.emit({"kind": "mixed", "round": self.number, "journal": None,
                           "consistency": None, "sweep": False, **fields, **measured,
                           **self.gate})
            store.drop()
        return names


def run(args: argparse.Namespace) -> tuple[Path, int]:
    name = f"concurrency{'_busy' if args.busy else ''}__{args.size}"
    path = raw_path(SLUG, name)
    if path.exists():
        if not args.replace:
            raise FileExistsError(f"{path} exists; pass --replace to start a new run")
        path.unlink()
    window = SMOKE if args.smoke else FULL
    counts: dict[str, tuple[int, ...]] = ({"process": SMOKE_COUNTS, "thread": SMOKE_COUNTS} if args.smoke
              else {"process": CLIENTS_PROCESS, "thread": CLIENTS_THREAD})
    readers = SMOKE_COUNTS[:1] if args.smoke else MIXED_READERS
    base = run_base(size=args.size, k=K, seed=SEED, load_seed=LOAD_SEED, format=FORMAT,
                    rounds=args.rounds, limit=args.limit, only=args.only, busy=args.busy,
                    smoke=args.smoke, window=vars(window), counts=counts)
    untouched = guard.snapshot()
    inputs = load_inputs(args.size, args.limit)
    plan = plan_writes(inputs.meta)
    root = args.root / args.size
    bundle = write_bundle(inputs, root, np.array(plan.update), np.array(plan.update_from))
    names = tuple(containers())
    vm = docker_vm()
    data = inputs.data
    everything = np.ones(len(data.vectors), dtype=bool)
    machine = Machine(names, vm, copy_bandwidth(SMOKE_COPY_GIB if args.smoke else 1.0),
                      host_cores(), data.query_vectors, data.vectors,
                      filtered_truth(data.vectors, data.query_vectors, everything), bundle)
    errors = {"n": 0}

    def emit(row: dict) -> None:
        errors["n"] += sum(int(row.get(f) or 0)
                           for f in ("errors", "warmup_errors", "writer_errors"))
        append_row(SLUG, name, {**base, **row})

    emit({"kind": "environment", "vm": vm, "containers": list(names),
          "limits": {c: container_limits(c) for c in (QDRANT_CONTAINER, PG_CONTAINER)},
          "copy_gbps": machine.copy_gbps, "host_cores": machine.host_cores,
          "rows": len(data.vectors), "queries": len(data.query_vectors)})
    print(f"machine: {vm['ncpu']} VM cpus, copy {machine.copy_gbps:.1f} GB/s, "
          f"{len(names)} containers", flush=True)
    own: set[str] = set()
    passed = attempts = 0
    while passed < args.rounds + int(not args.skip_warmup) and attempts < MAX_ROUND_ATTEMPTS:
        attempts += 1
        number = passed if not args.skip_warmup else passed + 1
        gate = wait_or_measure(args.busy, names)
        if gate.get("skipped"):
            emit({"kind": "round", "round": number, "status": "skipped", **gate})
            print(f"round {number}: skipped, machine not quiet", flush=True)
            continue
        made = {k: v for k, v in targets(root).items() if not args.only or k in args.only}
        for store, _variant in made.values():
            build(store, inputs)
            own.add(store.obj)
        warm = number == 0
        sink = (lambda _row: None) if warm else emit  # round 0 warms up and is not kept
        cells = Round(machine, window, counts, inputs, sink, gate, number)
        cells.calibrate(made)
        cells.stores(made)
        if not args.no_sweeps:
            cells.sweeps(made)
        if not args.no_mixed:
            own |= cells.mixed(root, readers, args.only)
        if not args.keep:
            for store, _variant in made.values():
                store.drop()
        if not warm:
            emit({"kind": "round", "round": number, "status": "passed", **gate})
        print(f"round {number}: {len(cells.rates)} cells{' (warm-up, not kept)' if warm else ''}",
              flush=True)
        passed += 1
    print(f"untouched: {guard.check_untouched(untouched, own)['checked']} objects", flush=True)
    return path, errors["n"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=["S", "L", "XL"], default="XL")
    parser.add_argument("--rounds", type=int, default=CONC_ROUNDS)
    parser.add_argument("--limit", type=int, help="first N questions only (trial runs)")
    parser.add_argument("--only", nargs="*", help="store names, e.g. qdrant numpy")
    parser.add_argument("--busy", action="store_true",
                        help="skip the quiet gate; rows go to concurrency_busy and say so")
    parser.add_argument("--smoke", action="store_true", help="short windows, 1 and 2 clients")
    parser.add_argument("--skip-warmup", action="store_true", help="no thrown-away round 0")
    parser.add_argument("--no-sweeps", action="store_true")
    parser.add_argument("--no-mixed", action="store_true")
    parser.add_argument("--root", type=Path, default=STORE_ROOT)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--keep", action="store_true")
    path, errors = run(parser.parse_args())
    print(path)
    if errors:
        print(f"{errors} queries or writes failed; see the errors, warmup_errors and "
              "failures fields")
        sys.exit(1)


if __name__ == "__main__":
    main()

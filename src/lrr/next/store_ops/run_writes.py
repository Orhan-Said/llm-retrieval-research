"""Benchmark 2: inserts, updates and deletes in every store, in its documented filter
configuration: write rates per batch size, then the freshness sequence with recall,
visibility, ghosts and cross-process readers after every phase.

    python -m lrr.next.store_ops.run_writes --size XL --repeats 5 --replace

Write rates are timed on a busy machine; every throughput row carries the load, and
rates are compared within a store only. Recall, visibility and counts do not depend
on load.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from lrr.bench.data import QUESTIONS
from lrr.bench.harness import load1, rotate
from lrr.corpus import questions_sha
from lrr.next.common import append_row, raw_path, run_base
from lrr.next.store_ops import guard
from lrr.next.store_ops.inputs import Inputs, load_inputs
from lrr.next.store_ops.lance_store import MetaLance
from lrr.next.store_ops.load import worker_env
from lrr.next.store_ops.local_stores import MaskedNumpy, MetaSqliteVec
from lrr.next.store_ops.meta import mask
from lrr.next.store_ops.pg_store import MetaPgvector
from lrr.next.store_ops.qdrant_store import MetaQdrant
from lrr.next.store_ops.run_filtered import evidence_scores
from lrr.next.store_ops.settings import (
    BY_NAME,
    LOAD_SEED,
    SEED,
    SLUG,
    STORE_ROOT,
    WRITE_BATCH,
    WRITE_BATCH_SWEEP,
    WRITE_FILTER,
    WRITE_REPEATS,
    K,
)
from lrr.next.store_ops.writes import (
    WritePlan,
    approx_visible,
    contents_after,
    new_row_recall,
    phase_scores,
    plan_writes,
    updated_vectors,
    visibility,
)

FORMAT = 1
Make = Callable[[str], Any]  # a store class of this package, built on one name


def factories(root: Path) -> dict[str, Make]:
    """Each store in its documented filter configuration, by the object name it gets."""
    return {
        "numpy": lambda obj: MaskedNumpy(root, obj),
        "sqlite": lambda obj: MetaSqliteVec(root, obj, partition=True),
        "lance_flat": lambda obj: MetaLance(root, obj, indexed=False, scalar=True),
        "lance_hnsw": lambda obj: MetaLance(root, obj, indexed=True, scalar=True),
        "qdrant": lambda obj: MetaQdrant(obj, payload_index=True, variants=("indexed",)),
        "seq_btree": lambda obj: MetaPgvector(obj, indexed=False, btree=True),
        "hnsw_btree": lambda obj: MetaPgvector(obj, indexed=True, btree=True),
    }


def ordered(inputs: Inputs, ids: tuple[int, ...] | np.ndarray) -> np.ndarray:
    """These ids in the load order every store uses."""
    return inputs.order[np.isin(inputs.order, np.asarray(ids))]


def build_with(store, inputs: Inputs, ids: np.ndarray, vectors: np.ndarray) -> float:
    store.fresh()
    store.drop()
    start = time.perf_counter()
    store.build(ids, vectors[ids], inputs.meta.take(ids))
    if isinstance(store, MetaQdrant):
        store.settle()
    return time.perf_counter() - start


def batches(ids: np.ndarray, size: int) -> list[np.ndarray]:
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def throughput_trial(store, inputs: Inputs, plan: WritePlan, batch: int) -> dict:
    vectors = inputs.data.vectors
    build_with(store, inputs, ordered(inputs, plan.base), vectors)
    new = ordered(inputs, plan.insert)
    calls, errors, failures = [], 0, {}
    start = time.perf_counter()
    for ids in batches(new, batch):
        before = time.perf_counter()
        try:
            store.insert(ids, vectors[ids], inputs.meta.take(ids))
        except Exception as error:  # noqa: BLE001 - counted; the row says which kind
            errors += 1
            failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1
            continue
        calls.append(round((time.perf_counter() - before) * 1000, 4))
    wall = time.perf_counter() - start
    info = store.info()
    return {"kind": "throughput", "store": store.name, "object": store.obj, "batch": batch,
            "rows_written": len(new), "calls": len(calls), "call_ms": calls, "wall_s": wall,
            "rows_per_s": len(new) / wall, "errors": errors, "failures": failures,
            "count": store.count(), "count_expected": len(plan.base) + len(plan.insert),
            "bytes_after": store.size_bytes(), "versions_after": info.get("versions"),
            "durability": store.durability(), "comparable": store.name != "numpy"}


def timed_pass(store, variant: str, queries: np.ndarray, f) -> tuple[list[list[int]], list, int]:
    answers, latencies, errors = [], [], 0
    for query in queries:
        start = time.perf_counter()
        try:
            answers.append(store.search(query, K, variant, f))
        except Exception:  # noqa: BLE001 - counted; scored as an answer that found nothing
            errors += 1
            answers.append([])
            continue
        latencies.append(round((time.perf_counter() - start) * 1000, 4))
    return answers, latencies, errors


def phase_row(store, inputs: Inputs, plan: WritePlan, phase: str, extra: dict) -> dict:
    """Both passes over every question after a phase, scored against the live rows."""
    data = inputs.data
    live_ids, live_vectors = contents_after(
        "deleted_maintained" if phase == "rebuilt" else phase, plan, data.vectors)
    variant = store.variants[0]
    f = BY_NAME[WRITE_FILTER]
    store.use_variant(variant, None, data.query_vectors[0], K)
    plain, latencies, errors = timed_pass(store, variant, data.query_vectors, None)
    store.use_variant(variant, f, data.query_vectors[0], K)
    filtered, filtered_latencies, filtered_errors = timed_pass(store, variant,
                                                              data.query_vectors, f)
    unfiltered = phase_scores(plain, live_ids, live_vectors, data.query_vectors)
    typed = phase_scores(filtered, live_ids, live_vectors, data.query_vectors,
                         m=mask(f, inputs.meta))
    top = np.argsort(-(data.query_vectors @ live_vectors.T), axis=1)[:, :K]
    evidence = evidence_scores(inputs, plain)
    plan_nodes = store.plan(variant, None, data.query_vectors[0]) \
        if isinstance(store, MetaLance) else {}
    return {"kind": "phase", "store": store.name, "object": store.obj, "phase": phase,
            "variant": variant, "recall_per_query": unfiltered["recall_per_query"],
            "filtered_recall_per_query": typed["recall_per_query"],
            "filtered_violations": typed["violations"], "evidence_per_query": evidence,
            "new_row_recall": new_row_recall(plain, live_ids[top].tolist(), set(plan.insert))
            if phase == "inserted" else None,
            "ghosts": unfiltered["ghosts"] + typed["ghosts"], "short": unfiltered["short"],
            "count": store.count(), "count_expected": len(live_ids),
            "latencies_ms": latencies, "filtered_latencies_ms": filtered_latencies,
            "errors": errors + filtered_errors, "info": store.info(), "plan": plan_nodes,
            "bytes": store.size_bytes(), "lookup_ok": None, "exact_ok": None,
            "approx_ok": None, "visible_n": 0, **extra}


def visible(store, plan: WritePlan, phase: str, vectors: np.ndarray) -> dict:
    ids = {"inserted": plan.visible_insert, "updated": plan.visible_update,
           "deleted": plan.visible_delete}[phase]
    current = vectors if phase == "inserted" else updated_vectors(plan, vectors)
    expected = {i: current[i] for i in ids}
    deleted = phase == "deleted"
    checks = visibility(store, list(ids), expected, deleted)
    approx = approx_visible(store, store.variants[0], list(ids), expected, deleted)
    ghosts = len(store.lookup(list(ids))) if deleted else 0
    return {**checks, "approx_ok": approx, "visible_n": len(ids), "lookup_ghosts": ghosts}


class Reader:
    """A reader in another process, opened before the inserts."""

    def __init__(self, spec: dict) -> None:
        self.process = subprocess.Popen([sys.executable, "-m", "lrr.next.store_ops.worker",
                                         "reader"], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True, env=worker_env(None))
        self.ask({"store": spec})

    def ask(self, payload: dict) -> dict:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"reader exited with {self.process.wait()}")
        return json.loads(line)

    def close(self) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"close": True}) + "\n")
        self.process.stdin.close()
        if self.process.wait(timeout=60) != 0:
            raise RuntimeError(f"reader exited with {self.process.returncode}")


def readers(store) -> dict[str, Reader]:
    spec = store.spec()
    if isinstance(store, MaskedNumpy):
        return {}
    if isinstance(store, MetaLance):
        return {"default": Reader({**spec, "consistency_s": None}),
                "consistency_0": Reader({**spec, "consistency_s": 0.0})}
    return {"normal": Reader(spec)}


def sequence(store, rebuilt, inputs: Inputs, plan: WritePlan, emit: Callable) -> None:
    vectors = inputs.data.vectors
    meta = inputs.meta
    build_with(store, inputs, ordered(inputs, plan.base), vectors)
    emit(phase_row(store, inputs, plan, "base", {}))
    watching = readers(store)
    if not watching:
        emit({"kind": "cross_process", "store": store.name, "applicable": False})
    steps: list[tuple[str, Callable[[np.ndarray], None], np.ndarray]] = [
        ("inserted", lambda ids: store.insert(ids, vectors[ids], meta.take(ids)),
         ordered(inputs, plan.insert)),
        ("updated", None, np.array(plan.update)),  # type: ignore[list-item]
        ("deleted", lambda ids: store.delete(ids), np.array(plan.delete)),
    ]
    source = dict(zip(plan.update, plan.update_from, strict=True))
    for phase, write, ids in steps:
        counts = store.vacuum_counts() if isinstance(store, MetaPgvector) else None
        start = time.perf_counter()
        for chunk in batches(ids, WRITE_BATCH):
            if phase == "updated":
                store.update(chunk, vectors[[source[int(i)] for i in chunk]])
            else:
                write(chunk)
        write_s = time.perf_counter() - start
        extra = {"write_s": write_s, **visible(store, plan, phase, vectors)}
        if counts is not None:
            after = store.vacuum_counts()
            extra["autovacuum_delta"] = {k: after[k] - counts[k] for k in after}
        emit(phase_row(store, inputs, plan, phase, extra))
        if phase == "inserted":
            seen = list(plan.visible_insert)
            payload = {"ids": seen, "vectors": vectors[seen].tolist()}
            for name, reader in watching.items():
                emit({"kind": "cross_process", "store": store.name, "reader": name,
                      "applicable": True, "visible_n": len(seen), **reader.ask(payload)})
                reader.close()  # closed before maintenance: LanceDB cleanup removes versions
        if phase in ("inserted", "deleted"):
            timings = store.maintain()
            emit(phase_row(store, inputs, plan, f"{phase}_maintained",
                           {"maintain_s": timings.get("maintain_s", 0.0), "maintain": timings}))
    live_ids, live_vectors = contents_after("deleted_maintained", plan, vectors)
    current = updated_vectors(plan, vectors)
    seconds = build_with(rebuilt, inputs, ordered(inputs, live_ids), current)
    emit(phase_row(rebuilt, inputs, plan, "rebuilt", {"build_s": seconds}))
    rebuilt.drop()
    del live_vectors


def run(size: str, repeats: int, only: list[str] | None, replace: bool, keep: bool,
        limit: int | None, root: Path, sweep: tuple[int, ...]) -> tuple[Path, int]:
    name = f"writes__{size}"
    path = raw_path(SLUG, name)
    if path.exists():
        if not replace:
            raise FileExistsError(f"{path} exists; pass --replace to start a new run")
        path.unlink()
    base = run_base(size=size, k=K, seed=SEED, load_seed=LOAD_SEED, format=FORMAT,
                    repeats=repeats, limit=limit, only=only, write_batch=WRITE_BATCH,
                    write_filter=WRITE_FILTER, questions_sha=questions_sha(QUESTIONS))
    untouched = guard.snapshot()
    inputs = load_inputs(size, limit)
    plan = plan_writes(inputs.meta)
    base = {**base, "rows": len(inputs.data.vectors), "queries": len(inputs.questions),
            "plan_sizes": {"base": len(plan.base), "insert": len(plan.insert),
                           "update": len(plan.update), "delete": len(plan.delete)}}
    counted = {"errors": 0}

    def emit(row: dict) -> None:
        counted["errors"] += int(row.get("errors") or 0)
        append_row(SLUG, name, {**base, **row, "repeat": current["repeat"],
                                "load1_now": load1()})

    current = {"repeat": 0}
    print(f"plan: base {len(plan.base)}, insert {len(plan.insert)}, update "
          f"{len(plan.update)}, delete {len(plan.delete)}", flush=True)
    made = {key: make for key, make in factories(root / size).items()
            if not only or key in only}
    own: set[str] = set()
    for repeat in range(repeats):
        current["repeat"] = repeat
        for key in rotate(list(made), repeat):
            for batch in (WRITE_BATCH, *sweep):
                store = made[key](f"ops_writes_{key}")
                own.add(store.obj)
                emit(throughput_trial(store, inputs, plan, batch))
                if not keep:
                    store.drop()
            store = made[key](f"ops_writes_{key}")
            rebuilt = made[key](f"ops_writes_rebuilt_{key}")
            own |= {store.obj, rebuilt.obj}
            sequence(store, rebuilt, inputs, plan, emit)
            if not keep:
                store.drop()
            print(f"repeat {repeat} {key:10} throughput {1 + len(sweep)} batch sizes, "
                  "sequence 7 phases", flush=True)
    print(f"untouched: {guard.check_untouched(untouched, own)['checked']} objects", flush=True)
    return path, counted["errors"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["S", "L", "XL"], default="XL")
    parser.add_argument("--repeats", type=int, default=WRITE_REPEATS)
    parser.add_argument("--limit", type=int, help="first N questions only (trial runs)")
    parser.add_argument("--only", nargs="*", choices=list(factories(Path())))
    parser.add_argument("--sweep", type=int, nargs="*", default=list(WRITE_BATCH_SWEEP),
                        help="batch sizes besides 32 (none for a trial)")
    parser.add_argument("--root", type=Path, default=STORE_ROOT)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    path, errors = run(args.size, args.repeats, args.only, args.replace, args.keep,
                       args.limit, args.root, tuple(args.sweep))
    print(path)
    if errors:
        print(f"{errors} queries or calls failed; see the errors and failures fields")
        sys.exit(1)


if __name__ == "__main__":
    main()

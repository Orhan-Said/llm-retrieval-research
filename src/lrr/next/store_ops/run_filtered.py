"""Benchmark 1: filtered vector search in every store, against the exact filtered
answer, with the search path Qdrant took and the plan Postgres and LanceDB chose.

    python -m lrr.next.store_ops.run_filtered --size XL --builds 3 --rounds 5 --replace

Every store is built from nothing on `ops_filter_*` names in one seeded load order,
`--builds` times; after each build every variant answers every question under every
filter and without one. Then `--rounds` latency rounds (plus a warm-up round that is
thrown away) time a sample of questions, rotating stores, variants and filters. The
reproduction checks run last. All objects are dropped at the end unless `--keep`.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import sqlite3
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psycopg
from qdrant_client import QdrantClient

from lrr.bench.data import QUESTIONS
from lrr.bench.harness import floor_pass, load1, rotate
from lrr.corpus import questions_sha
from lrr.metrics import recall_at_k
from lrr.next.common import append_row, raw_path, run_base
from lrr.next.store_ops import guard, reproduce
from lrr.next.store_ops.inputs import Inputs, load_inputs
from lrr.next.store_ops.lance_store import MetaLance
from lrr.next.store_ops.local_stores import MaskedNumpy, MetaSqliteVec
from lrr.next.store_ops.meta import Truth, filtered_recall, filtered_truth, lift, mask
from lrr.next.store_ops.pg_store import MetaPgvector, pg_environment
from lrr.next.store_ops.qdrant_store import MetaQdrant, path_delta, read_telemetry
from lrr.next.store_ops.settings import (
    FILTER_BUILDS,
    FILTERS,
    LATENCY_PER_TYPE,
    LOAD_SEED,
    POSTGRES,
    QDRANT,
    ROUNDS,
    SEED,
    SLUG,
    STORE_ROOT,
    Filter,
    K,
)
from lrr.retrieval.latency import sample

FORMAT = 1  # raise when rows change in a way the summary must not read as the old ones
ORDER_TOLERANCE = 1e-6
SCOPE_SOURCE = "division from the vault generator (lrr.vault.build.make), not frontmatter"
LIBRARIES = ("lancedb", "sqlite-vec", "qdrant-client", "psycopg", "numpy", "pyarrow")


def stores(root: Path, only: list[str] | None) -> list:
    """The stores of benchmark 1, made only when selected (server stores connect)."""
    made: list[tuple[str, Callable[[], object]]] = [
        ("ops_filter_numpy", lambda: MaskedNumpy(root, "ops_filter_numpy")),
        ("ops_filter_meta", lambda: MetaSqliteVec(root, "ops_filter_meta", partition=False)),
        ("ops_filter_partition",
         lambda: MetaSqliteVec(root, "ops_filter_partition", partition=True)),
        ("ops_filter_flat", lambda: MetaLance(root, "ops_filter_flat", False, False)),
        ("ops_filter_flat_scalar", lambda: MetaLance(root, "ops_filter_flat_scalar", False, True)),
        ("ops_filter_hnsw_lance", lambda: MetaLance(root, "ops_filter_hnsw", True, False)),
        ("ops_filter_hnsw_scalar", lambda: MetaLance(root, "ops_filter_hnsw_scalar", True, True)),
        ("ops_filter_default", lambda: MetaQdrant("ops_filter_default", False,
                                                  variants=("default", "exact"))),
        ("ops_filter_indexed", lambda: MetaQdrant("ops_filter_indexed", True)),
        ("ops_filter_fst1000", lambda: MetaQdrant("ops_filter_fst1000", True, 1000)),
        ("ops_filter_seq", lambda: MetaPgvector("ops_filter_seq", False, False)),
        ("ops_filter_seq_btree", lambda: MetaPgvector("ops_filter_seq_btree", False, True)),
        ("ops_filter_hnsw", lambda: MetaPgvector("ops_filter_hnsw", True, False)),
        ("ops_filter_hnsw_btree", lambda: MetaPgvector("ops_filter_hnsw_btree", True, True)),
    ]
    return [make() for key, make in made if not only or key in only]


def environment() -> dict:
    with psycopg.connect(POSTGRES, autocommit=True) as db:
        pg = pg_environment(db)
    client = QdrantClient(**QDRANT, prefer_grpc=False)
    version = client.info().version
    client.close()
    return {"kind": "environment", **pg, "qdrant_version": version,
            "libraries": {name: importlib.metadata.version(name) for name in LIBRARIES}
            | {"sqlite": sqlite3.sqlite_version}}


def filter_rows(inputs: Inputs) -> tuple[list[dict], dict[str, Truth], dict[str, np.ndarray]]:
    data = inputs.data
    masks = {f.name: mask(f, inputs.meta) for f in FILTERS}
    masks = {name: m for name, m in masks.items() if m.any()}
    masks["none"] = np.ones(len(data.vectors), dtype=bool)
    truths = {name: filtered_truth(data.vectors, data.query_vectors, m)
              for name, m in masks.items()}
    rows = []
    for f in FILTERS:
        if f.name not in masks:
            rows.append({"kind": "filter_meta", "filter": f.name, "chunks": 0,
                         "skipped": "no row passes at this size"})
            continue
        m = masks[f.name]
        docs = np.array(data.docs)
        per_query = evidence_scores(inputs, truths[f.name].top.tolist()) \
            if f.family == "scope" else None
        rows.append({"kind": "filter_meta", "filter": f.name, "family": f.family,
                     "target": f.target, "definition": f.definition(), "chunks": int(m.sum()),
                     "notes": len(set(docs[m].tolist())), "selectivity": float(m.mean()),
                     "lift": lift(data.query_vectors, data.vectors, m),
                     "evidence_exact": float(np.mean(per_query)) if per_query else None,
                     "evidence_exact_per_query": per_query, "scope_source": SCOPE_SOURCE})
    return rows, truths, masks


def evidence_scores(inputs: Inputs, answers: list[list[int]]) -> list[float]:
    """Evidence recall by note for the answerable questions, as run_vectors scores it."""
    docs = inputs.data.docs
    return [recall_at_k([docs[r] for r in rows if 0 <= r < len(docs)], inputs.evidence[i], K)
            for i, rows in enumerate(answers) if inputs.evidence[i]]


def check_pass(store, variant: str, f: Filter | None, inputs: Inputs, truth: Truth,
               m: np.ndarray, analyze: bool) -> dict:
    """Every question once under one variant and filter, scored against the exact
    filtered answer; Qdrant's search paths and the plan beside it."""
    data = inputs.data
    probe = data.query_vectors[0]
    qdrant = isinstance(store, MetaQdrant)
    status_before = store.info() if qdrant else {}
    before = read_telemetry(store.obj) if qdrant and f is not None else None
    store.use_variant(variant, f, probe, K)
    answers, errors, failures = [], 0, {}
    for query in data.query_vectors:
        try:
            answers.append(store.search(query, K, variant, f))
        except Exception as error:  # noqa: BLE001 - counted; the row says which kind
            errors += 1
            failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1
            answers.append([])
    paths = path_delta(before, read_telemetry(store.obj), len(answers)) if before else {}
    scored = [filtered_recall(data.vectors, q, rows, float(truth.kth[i]), m)
              for i, (q, rows) in enumerate(zip(data.query_vectors, answers, strict=True))]
    order = sum(1 for q, rows in zip(data.query_vectors, answers, strict=True)
                if np.any(np.diff(data.vectors[rows] @ q) > ORDER_TOLERANCE))
    name = f.name if f else "none"
    plan = (store.plans.get(f"{variant}/{name}", {}) if isinstance(store, MetaPgvector)
            else store.plan(variant, f, probe) if isinstance(store, MetaLance) else {})
    scope = f is None or f.family == "scope"
    return {"kind": "check", "store": store.name, "variant": variant, "filter": name,
            "family": f.family if f else "none", "object": store.obj,
            "recall_per_query": [s[0] for s in scored],
            "evidence_per_query": evidence_scores(inputs, answers) if scope else None,
            "returned_per_query": [len(rows) for rows in answers],
            "violations": sum(s[1] for s in scored),
            "short": sum(len(r) < min(K, int(m.sum())) for r in answers),
            "errors": errors, "failures": failures, "order_violations": order, "paths": paths,
            "plan": plan, "explain_analyze": store.plan(variant, f, probe)
            if analyze and isinstance(store, MetaPgvector) else None,
            "status_before": status_before.get("status"),
            "status_after": store.info().get("status") if qdrant else None}


def build_row(store, inputs: Inputs, build: int) -> dict:
    order = inputs.order
    store.fresh()
    store.drop()
    before = load1()
    start = time.perf_counter()
    phases = store.build(order, inputs.data.vectors[order], inputs.meta.take(order))
    seconds = time.perf_counter() - start
    extra = {}
    if isinstance(store, MetaQdrant):
        extra = {"settle": store.settle(), "config": store.config(),
                 "segments": [{"uuid": u, "num_points": s["num_points"]}
                              for u, s in read_telemetry(store.obj).items()]}
    return {"kind": "build", "store": store.name, "object": store.obj, "build": build,
            "build_s": round(seconds, 4), "phases": {k: round(v, 4) for k, v in phases.items()},
            "bytes": store.size_bytes(), "info": store.info(), "load1_before": before, **extra}


def latency_round(made: list, inputs: Inputs, picked: list[int], round_: int) -> list[dict]:
    filters: list[Filter | None] = [None, *FILTERS]
    vectors = inputs.data.query_vectors[picked]
    rows = []
    for store in rotate(made, round_):
        for variant in rotate(list(store.variants), round_):
            for f in rotate(filters, round_):
                if f is not None and not mask(f, inputs.meta).any():
                    continue
                store.use_variant(variant, f, vectors[0], K)
                latencies, errors = [], 0
                for query in vectors:
                    start = time.perf_counter()
                    try:
                        store.search(query, K, variant, f)
                    except Exception:  # noqa: BLE001 - counted; a failed query has no latency
                        errors += 1
                        continue
                    latencies.append(round((time.perf_counter() - start) * 1000, 4))
                rows.append({"kind": "latency", "store": store.name, "variant": variant,
                             "object": store.obj, "filter": f.name if f else "none",
                             "round": round_, "latencies_ms": latencies, "errors": errors})
        if hasattr(store, "floor"):
            rows.append({"kind": "floor", "store": store.name, "object": store.obj,
                         "round": round_, "latencies_ms": floor_pass(store)})
    return rows


def run(size: str, builds: int, rounds: int, only: list[str] | None, replace: bool,
        keep: bool, limit: int | None, root: Path, checks: bool) -> tuple[Path, int]:
    name = f"filtered__{size}"
    path = raw_path(SLUG, name)
    if path.exists():
        if not replace:
            raise FileExistsError(f"{path} exists; pass --replace to start a new run")
        path.unlink()
    base = run_base(size=size, k=K, seed=SEED, load_seed=LOAD_SEED, format=FORMAT,
                    builds=builds, rounds=rounds, limit=limit, only=only,
                    questions_sha=questions_sha(QUESTIONS), scope_source=SCOPE_SOURCE)
    untouched = guard.snapshot()
    inputs = load_inputs(size, limit)
    base = {**base, "rows": len(inputs.data.vectors), "dim": int(inputs.data.vectors.shape[1]),
            "queries": len(inputs.questions)}
    counted = {"errors": 0}

    def emit(row: dict) -> None:
        counted["errors"] += int(row.get("errors") or 0)
        append_row(SLUG, name, {**base, **row, "load1_now": load1()})

    emit(environment())
    meta_rows, truths, masks = filter_rows(inputs)
    for row in meta_rows:
        emit(row)
    print(f"inputs: {len(inputs.data.vectors)} rows, {len(inputs.questions)} questions, "
          f"{len(meta_rows)} filters", flush=True)
    made = stores(root / size, only)
    filters: list[Filter | None] = [None, *(f for f in FILTERS if f.name in masks)]
    checks_kept: list[dict] = []
    for build in range(builds):
        for store in rotate(made, build):
            emit(build_row(store, inputs, build))
            for variant in store.variants:
                for f in filters:
                    key = f.name if f else "none"
                    row = {**check_pass(store, variant, f, inputs, truths[key], masks[key],
                                        analyze=build == 0), "build": build}
                    emit(row)
                    checks_kept.append(row)
            print(f"build {build} {store.name:14} {store.obj:24} checks "
                  f"{len(store.variants) * len(filters)}", flush=True)
    picked = [inputs.ids.index(q["id"]) for q in sample(inputs.questions, LATENCY_PER_TYPE, SEED)]
    for round_ in range(rounds + 1):  # round 0 warms every store up and is not kept
        latency = latency_round(made, inputs, picked, round_)
        if round_:
            for row in latency:
                emit(row)
        print(f"round {round_}: {len(latency)} passes of {len(picked)} questions", flush=True)
    if checks:
        rows, rerun = reproduce.rerun_published(inputs, root / size, base, keep)
        rows += reproduce.per_question(checks_kept, rerun, inputs, base)
        rows += reproduce.scope_rows(meta_rows) if size == "XL" else []
        for row in rows:
            emit(row)
        print(f"reproduce: {len(rows)} rows, {sum(r['reproduces'] for r in rows)} reproduce",
              flush=True)
    if not keep:
        for store in made:
            store.drop()
    own = {s.obj for s in made} | set(reproduce.REPRO_NAMES.values())
    print(f"untouched: {guard.check_untouched(untouched, own)['checked']} objects", flush=True)
    return path, counted["errors"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["S", "L", "XL"], default="XL")
    parser.add_argument("--builds", type=int, default=FILTER_BUILDS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--limit", type=int, help="first N questions only (trial runs)")
    parser.add_argument("--only", nargs="*", help="store objects to run, e.g. ops_filter_seq")
    parser.add_argument("--root", type=Path, default=STORE_ROOT,
                        help="folder of the local stores (a scratch folder for trials)")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--keep", action="store_true", help="do not drop the ops_ objects")
    parser.add_argument("--no-reproduce", action="store_true")
    args = parser.parse_args()
    path, errors = run(args.size, args.builds, args.rounds, args.only, args.replace,
                       args.keep, args.limit, args.root, not args.no_reproduce)
    print(path)
    if errors:
        print(f"{errors} queries or calls failed; see the errors and failures fields")
        sys.exit(1)


if __name__ == "__main__":
    main()

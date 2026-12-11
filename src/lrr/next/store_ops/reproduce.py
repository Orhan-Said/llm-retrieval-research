"""Reproduction checks of the filtered benchmark (rows of kind `reproduce`).

R1 reruns the published local classes unchanged, R2 the published server classes at
new `ops_repro_` names; both compare their means with every build row of the same
store in results/raw/bench/vectors__<size>.jsonl, which stores means only. R2b holds
the new classes' unfiltered exact answers against the rerun published classes,
question by question. R3 (XL only, informational) sets exact evidence recall under
scope1 and scope10 beside the published numpy value at S and L.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from lrr.bench.harness import query_pass
from lrr.bench.stores_local import LanceStore, NumpyStore, SqliteVecStore
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.metrics import recall_at_k
from lrr.next.common import reproduce_row
from lrr.next.store_ops.dialects import published_at
from lrr.next.store_ops.inputs import Inputs
from lrr.next.store_ops.settings import PUBLISHED_BENCH, K
from lrr.store import read_rows
from lrr.summary_checks import made_by

FIELDS = {"quality": "recall", "task_quality": "evidence"}
REPRO_NAMES = {"pgvector": "ops_repro_pgvector", "qdrant": "ops_repro_qdrant"}
# new class and variant whose unfiltered exact pass is held against each published one
NEW_EXACT = {"numpy": ("numpy", "masked"), "sqlite-vec": ("sqlite-vec", "meta"),
             "lancedb": ("lancedb", "prefilter"), "pgvector": ("pgvector", "seq"),
             "qdrant": ("qdrant", "exact")}


def published_builds(size: str) -> list[dict]:
    return [r for r in read_rows(PUBLISHED_BENCH / f"vectors__{size}.jsonl")
            if r.get("kind") == "build"]


def reproduce_mean_row(label: str, published: list[float], rerun: float | None,
                       published_rows: list[dict], tolerance: float = 0.0) -> dict:
    """The mean-level counterpart of `common.reproduce_row`, for published files that
    store means only: every published value must equal the rerun within `tolerance`."""
    made = made_by(published_rows)
    gaps = [abs(p - rerun) for p in published] if rerun is not None else []
    return {"label": label, "published": published, "rerun": rerun,
            "max_abs_diff": max(gaps) if gaps else None,
            "reproduces": bool(gaps) and max(gaps) <= tolerance,
            "published_code": made["code"], "published_commit": made["commit"]}


def _judges(inputs: Inputs, scores: list[dict]) -> tuple[Callable, Callable]:
    """The judges of run_vectors (recall by value, evidence by note), also keeping
    every question's scores."""
    data = inputs.data

    def recall(_variant: str, i: int, rows: list) -> float:
        value = data.recall(i, rows)
        scores[i]["recall"] = value
        return value

    def evidence(_variant: str, i: int, rows: list) -> float | None:
        if not inputs.evidence[i]:
            return None
        value = recall_at_k([data.docs[r] for r in rows if 0 <= r < len(data.docs)],
                            inputs.evidence[i], K)
        scores[i]["evidence"] = value
        return value

    return recall, evidence


def rerun_published(inputs: Inputs, root: Path, base: dict,
                    keep: bool) -> tuple[list[dict], dict[str, list[dict]]]:
    """R1 and R2 rows, and the rerun classes' per-question scores by store name."""
    folder = root / "published"
    stores = [("R1", NumpyStore(folder)), ("R1", SqliteVecStore(folder)),
              ("R1", LanceStore(folder, indexed=False)),
              ("R2", published_at(PgvectorStore(indexed=False), REPRO_NAMES["pgvector"])),
              ("R2", published_at(QdrantStore(forced=False), REPRO_NAMES["qdrant"]))]
    builds = published_builds(inputs.size)
    rows, per_question = [], {}
    for check, store in stores:
        store.drop()  # type: ignore[attr-defined]
        store.build(inputs.data)  # type: ignore[attr-defined]
        scores = [{"id": q, "recall": None, "evidence": None, **_version(base)}
                  for q in inputs.ids]
        recall, evidence = _judges(inputs, scores)
        result = query_pass(store, "exact", list(inputs.data.query_vectors), K, recall, K,
                            evidence)
        name = store.name  # type: ignore[attr-defined]
        mine = [b for b in builds if b["store"] == name]
        for field in FIELDS:
            published = [float(b[field]["exact"]) for b in mine]
            rows.append({"kind": "reproduce", "check": check, "store": name,
                         "variant": "exact", "field": field, "errors": result["errors"],
                         **reproduce_mean_row(f"{check} {name} {field}", published,
                                              result[field], mine)})
        per_question[name] = scores
        if not keep:
            store.drop()  # type: ignore[attr-defined]
    return rows, per_question


def _version(base: dict) -> dict:
    return {"code": base["code"], "commit": base["commit"]}


def per_question(new_checks: list[dict], rerun: dict[str, list[dict]], inputs: Inputs,
                 base: dict) -> list[dict]:
    """R2b: per question, the new classes' unfiltered exact pass (permuted load order)
    against the rerun published class of the same store, at tolerance 0."""
    rows = []
    for published_name, (store, variant) in NEW_EXACT.items():
        found = [c for c in new_checks if c["store"] == store and c["variant"] == variant
                 and c["filter"] == "none" and c["build"] == 0]
        if not found or published_name not in rerun:
            continue
        check = found[0]
        answerable = iter(check["evidence_per_query"] or [])
        new = [{"id": q, "recall": r, "evidence": next(answerable) if inputs.evidence[i]
                else None, **_version(base)}
               for i, (q, r) in enumerate(zip(inputs.ids, check["recall_per_query"],
                                              strict=True))]
        rows.append({"kind": "reproduce", "check": "R2b", "store": published_name,
                     "variant": variant, "field": "recall,evidence",
                     **reproduce_row(rerun[published_name], new, ("recall", "evidence"))})
    return rows


def scope_rows(filter_meta: list[dict]) -> list[dict]:
    """R3 at XL: exact filtered evidence recall under scope1 and scope10 beside the
    published numpy evidence recall of the S and L vaults. Informational."""
    rows = []
    for name, size in (("scope1", "S"), ("scope10", "L")):
        meta = next((m for m in filter_meta if m["filter"] == name), None)
        builds = [b for b in published_builds(size) if b["store"] == "numpy"]
        if meta is None or not builds:
            continue
        rows.append({"kind": "reproduce", "check": "R3", "store": "numpy", "variant": name,
                     "field": "task_quality", "informational": True,
                     **reproduce_mean_row(f"R3 {name} against {size}",
                                          [float(b["task_quality"]["exact"]) for b in builds],
                                          meta["evidence_exact"], builds)})
    return rows

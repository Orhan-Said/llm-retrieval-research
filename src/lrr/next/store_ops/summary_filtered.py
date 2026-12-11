"""Summary tables of benchmark 1 (filtered search) from one raw file:

    python -m lrr.next.store_ops.summary_filtered --size XL

`filtered` (one row per store, variant and filter), `filtered_pairs` (the primary
default-against-documented pairs, paired over questions), `filter_cost` (filtered
against unfiltered recall of the approximate stores) and `reproduce`. Every table is
stamped with the one code version of its raw file; a file of mixed versions is
refused. Only these four tables are rewritten, so the other summary can be rerun
alone.
"""

from __future__ import annotations

import argparse
import json
from statistics import median

import numpy as np

from lrr.next.common import holm, paired_row, read_rows, same_code, write_table
from lrr.next.store_ops.load import percentile
from lrr.next.store_ops.meta import equivalent
from lrr.next.store_ops.settings import EXACT_STORES, P95_MIN_N, SLUG

# (store, default, documented, plan condition): the primary pairs, fixed in advance.
# The plan condition is set for the iterative-scan pairs, which compare a setting of
# the HNSW scan and mean nothing when the planner did not use the HNSW index.
PAIRS = (("sqlite-vec", "meta", "partition", False), ("lancedb", "prefilter", "scalar", False),
         ("lancedb-hnsw", "ef15", "ef15-scalar", False), ("qdrant", "default", "indexed", False),
         ("pgvector", "seq", "btree", False), ("pgvector-hnsw", "off", "strict", True),
         ("pgvector-hnsw", "relaxed", "strict", True),
         ("pgvector-hnsw", "strict", "strict-btree", False))
OTHER_PATH = "planner chose another path"
PATHS = {"path_plain": "filtered_plain", "path_small": "filtered_small_cardinality",
         "path_large": "filtered_large_cardinality", "path_acorn": "filtered_acorn",
         "path_exact": "filtered_exact"}
NONE_META = {"family": "none", "selectivity": 1.0, "lift": 1.0, "evidence_exact": None}


def _kind(rows: list[dict], kind: str) -> list[dict]:
    return [r for r in rows if r.get("kind") == kind]


def _spread(values: list[float]) -> tuple[float | None, float | None, float | None]:
    return (median(values), min(values), max(values)) if values else (None, None, None)


def _checks(rows: list[dict]) -> dict[tuple[str, str, str], list[dict]]:
    """Check rows by (store, variant, filter), in build order."""
    grouped: dict[tuple[str, str, str], list[dict]] = {}
    for row in sorted(_kind(rows, "check"), key=lambda r: r["build"]):
        grouped.setdefault((row["store"], row["variant"], row["filter"]), []).append(row)
    return grouped


def _mean(values: list[float]) -> float:
    return float(np.mean(values))


def _per_question(builds: list[dict], field: str) -> list[float] | None:
    """Per-question values averaged over builds (None when a build lacks them)."""
    lists = [b.get(field) for b in builds]
    if not lists or any(v is None for v in lists):
        return None
    return np.mean(np.array(lists, dtype=float), axis=0).tolist()


def _latency(rows: list[dict], store: str, variant: str, filter_: str) -> dict:
    timed = [r for r in _kind(rows, "latency")
             if (r["store"], r["variant"], r["filter"]) == (store, variant, filter_)]
    p50s = [percentile(r["latencies_ms"], 0.5, 1) for r in timed if r["latencies_ms"]]
    pooled = [v for r in timed for v in r["latencies_ms"]]
    floors = [percentile(r["latencies_ms"], 0.5, 1) for r in _kind(rows, "floor")
              if r["store"] == store and r["latencies_ms"]]
    p50, low, high = _spread([v for v in p50s if v is not None])
    return {"rounds": len(timed), "p50_ms": p50, "p50_ms_min": low, "p50_ms_max": high,
            "p95_ms": percentile(pooled, 0.95, P95_MIN_N),
            "floor_p50_ms": median([v for v in floors if v is not None]) if floors else None,
            "latency_errors": sum(r["errors"] for r in timed)}


def _paths(builds: list[dict]) -> dict:
    found = [b["paths"] for b in builds if b.get("paths")]
    if not found:
        return dict.fromkeys([*PATHS, "path_cover", "path_status"])
    ok = all(p.get("status") == "ok" for p in found)
    out = {name: median(p.get(key) or 0 for p in found) if ok else None
           for name, key in PATHS.items()}
    covers = [p["cover"] for p in found if p.get("cover") is not None]
    return {**out, "path_cover": median(covers) if ok and covers else None,
            "path_status": "ok" if ok else "unknown"}


def _plan(builds: list[dict]) -> dict:
    plans = [b.get("plan") or {} for b in builds]
    uses = [p["uses_hnsw"] for p in plans if "uses_hnsw" in p]
    text = " | ".join(plans[0].get("nodes", [])) if plans else ""
    flat = [p["flat_node"] for p in plans if p.get("flat_node")]
    return {"uses_hnsw": all(uses) if uses else None, "plan": text,
            "flat_node": flat[0] if flat else None}


def filtered(rows: list[dict]) -> list[dict]:
    made = same_code(rows)
    meta = {m["filter"]: m for m in _kind(rows, "filter_meta")}
    grouped = _checks(rows)
    loads = [r["load1_now"] for r in rows if r.get("load1_now") is not None]
    out = []
    for (store, variant, filter_), builds in sorted(grouped.items()):
        recall = [_mean(b["recall_per_query"]) for b in builds]
        evidence = [_mean(b["evidence_per_query"]) for b in builds
                    if b.get("evidence_per_query")]
        plain = grouped.get((store, variant, "none"), [])
        short = [b["short"] for b in builds]
        info = meta.get(filter_, NONE_META)
        mid, low, high = _spread(recall)
        ev, ev_low, ev_high = _spread(evidence)
        out.append({"size": builds[0].get("size"), "store": store, "variant": variant,
                    "filter": filter_, "family": info.get("family"),
                    "selectivity": info.get("selectivity"), "lift": info.get("lift"),
                    "builds": len(builds), "n": len(builds[0]["recall_per_query"]),
                    "recall": mid, "recall_min": low, "recall_max": high,
                    "unfiltered_recall": median(_mean(b["recall_per_query"]) for b in plain)
                    if plain else None,
                    "short_queries": median(short), "short_queries_max": max(short),
                    "violations": sum(b["violations"] for b in builds),
                    "order_violations": sum(b.get("order_violations", 0) for b in builds),
                    "evidence": ev, "evidence_min": ev_low, "evidence_max": ev_high,
                    "evidence_exact": info.get("evidence_exact"), **_paths(builds),
                    **_plan(builds), **_latency(rows, store, variant, filter_),
                    "errors": sum(b["errors"] for b in builds),
                    "load1_min": min(loads) if loads else None,
                    "load1_max": max(loads) if loads else None, **made})
    for row in out:
        row["errors"] += row.pop("latency_errors")
    return out


def _builds_agree(a: list[dict], b: list[dict], field: str, pooled: float) -> bool:
    diffs = [_mean(x[field]) - _mean(y[field]) for x, y in zip(a, b, strict=True)]
    sign = np.sign(pooled)
    return all(np.sign(d) == sign for d in diffs)


def filtered_pairs(rows: list[dict]) -> list[dict]:
    grouped = _checks(rows)
    filters = sorted({f for (_s, _v, f) in grouped if f != "none"})
    out = []
    for store, a, b, needs_plan in PAIRS:
        for filter_ in filters:
            first, second = grouped.get((store, a, filter_)), grouped.get((store, b, filter_))
            if not first or not second or len(first) != len(second):
                continue
            hnsw = all((x.get("plan") or {}).get("uses_hnsw") for x in first + second)
            status = OTHER_PATH if needs_plan and not hnsw else "ok"
            for measure, field in (("recall", "recall_per_query"),
                                   ("evidence", "evidence_per_query")):
                values_a, values_b = _per_question(first, field), _per_question(second, field)
                if values_a is None or values_b is None:
                    continue
                pair = paired_row(values_a, values_b)
                out.append({"store": store, "filter": filter_, "a": a, "b": b,
                            "measure": measure, **pair,
                            "builds_agree": _builds_agree(first, second, field, pair["diff"]),
                            "status": status})
    adjusted = holm([row["p"] for row in out])
    return [{**row, "p_holm": p, "family_size": len(out)}
            for row, p in zip(out, adjusted, strict=True)]


def filter_cost(rows: list[dict]) -> list[dict]:
    """Per approximate store, variant and filter: per-question filtered recall
    against the unfiltered recall of the same builds, each against its own truth."""
    grouped = _checks(rows)
    out = []
    for (store, variant, filter_), builds in sorted(grouped.items()):
        if store in EXACT_STORES or variant == "exact" or filter_ == "none":
            continue
        plain = grouped.get((store, variant, "none"))
        if not plain or len(plain) != len(builds):
            continue
        filtered_q = _per_question(builds, "recall_per_query")
        plain_q = _per_question(plain, "recall_per_query")
        if filtered_q is None or plain_q is None:
            continue
        pair = paired_row(filtered_q, plain_q)
        out.append({"store": store, "variant": variant, "filter": filter_, "n": pair["n"],
                    "filtered": pair["mean_a"], "unfiltered": pair["mean_b"],
                    "diff": pair["diff"], "low": pair["low"], "high": pair["high"],
                    "equivalent": equivalent([(pair["low"], pair["high"])])})
    return out


def reproduce(rows: list[dict]) -> list[dict]:
    columns = ("check", "store", "variant", "field", "published", "rerun", "reproduces",
               "compared", "differing", "max_abs_diff", "informational", "published_code",
               "published_commit")
    out = []
    for row in _kind(rows, "reproduce"):
        picked = {c: row.get(c) for c in columns}
        if isinstance(picked["published"], list):
            picked["published"] = json.dumps(picked["published"])
        out.append(picked)
    return out


def filtered_tables(rows: list[dict]) -> dict[str, list[dict]]:
    """All four tables, each row stamped with the one code version of `rows`."""
    made = same_code(rows)
    built = {"filtered": filtered(rows), "filtered_pairs": filtered_pairs(rows),
             "filter_cost": filter_cost(rows), "reproduce": reproduce(rows)}
    return {name: [{**row, **made} for row in table] for name, table in built.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=["S", "L", "XL"], default="XL")
    args = parser.parse_args()
    rows = read_rows(SLUG, f"filtered__{args.size}")
    if not rows:
        raise SystemExit(f"no rows in filtered__{args.size}; run run_filtered first")
    try:
        tables = filtered_tables(rows)
    except ValueError as error:
        raise SystemExit(f"lrr.next.store_ops.summary_filtered: {error}") from None
    for name, table in tables.items():
        path = write_table(SLUG, name, table)
        print(f"table {name}: {len(table)} rows {path or '(none written)'}", flush=True)
    pairs = tables["filtered_pairs"]
    if pairs:
        n = pairs[0]["family_size"]
        print(f"about {n / 20:.0f} of {n} intervals could exclude zero by chance", flush=True)


if __name__ == "__main__":
    main()

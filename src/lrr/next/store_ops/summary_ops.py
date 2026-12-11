"""Summary tables of benchmarks 2 (writes) and 3 (concurrency):

    python -m lrr.next.store_ops.summary_ops --size XL

From writes__<size>.jsonl: `writes_throughput`, `writes_phases`, `writes_pairs`. From
concurrency__<size>.jsonl: `concurrency` and `mixed`. From concurrency_busy__<size>.jsonl
(runs with --busy): `concurrency_busy` and `mixed_busy`, kept in their own tables so a
number from a busy machine can never be read from the clean ones; their rows are never
reportable. Each table takes its stamp from its own raw file.

The calibration cells (store `null`, variant `floor`) stay in the concurrency tables
with `calibration` true and are never reportable. A mixed row's `reader_p95_ms_alone`
is the same store and variant read by as many process clients in the same round.
"""

from __future__ import annotations

import argparse
from collections import Counter
from statistics import median

import numpy as np

from lrr.next.common import paired_row, raw_path, read_rows, same_code, write_table
from lrr.next.store_ops.load import percentile
from lrr.next.store_ops.meta import equivalent
from lrr.next.store_ops.settings import GENERATOR_RATIO_MAX, P95_MIN_N, SLUG

PAIR_MEASURES = (("unfiltered", "recall_per_query"), ("type10", "filtered_recall_per_query"))
CALIBRATION_VARIANTS = ("null", "floor")


def _kind(rows: list[dict], kind: str) -> list[dict]:
    return [r for r in rows if r.get("kind") == kind]


def _spread(values: list) -> tuple:
    kept = [v for v in values if v is not None]
    return (median(kept), min(kept), max(kept)) if kept else (None, None, None)


def _mid(values: list) -> float | None:
    kept = [v for v in values if v is not None]
    return median(kept) if kept else None


def _group(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault(tuple(row.get(k) for k in keys), []).append(row)
    return dict(sorted(grouped.items(), key=lambda item: tuple(str(v) for v in item[0])))


def _loads(rows: list[dict]) -> dict:
    loads = [r["load1_now"] for r in rows if r.get("load1_now") is not None]
    return {"load1_min": min(loads) if loads else None,
            "load1_max": max(loads) if loads else None}


def writes_throughput(rows: list[dict]) -> list[dict]:
    out = []
    for (store, batch), trials in _group(_kind(rows, "throughput"), ("store", "batch")).items():
        rate, low, high = _spread([t["rows_per_s"] for t in trials])
        calls = [v for t in trials for v in t["call_ms"]]
        out.append({"store": store, "batch": batch, "repeats": len(trials), "rows_per_s": rate,
                    "rows_per_s_min": low, "rows_per_s_max": high,
                    "call_p50_ms": percentile(calls, 0.5, 1),
                    "call_p95_ms": percentile(calls, 0.95, P95_MIN_N),
                    "errors": sum(t["errors"] for t in trials),
                    "count_ok": all(t["count"] == t["count_expected"] for t in trials),
                    "durability": str(trials[0].get("durability")),
                    "comparable": trials[0].get("comparable"), **_loads(trials)})
    return out


def _cross_process(rows: list[dict], store: str) -> tuple[str | None, int | None]:
    seen = [r for r in _kind(rows, "cross_process") if r["store"] == store and r["applicable"]]
    if not seen:
        return None, None
    by_reader = _group(seen, ("reader",))
    text = "; ".join(f"{reader[0]}={min(r['lookup_ok'] for r in group)}"
                     for reader, group in by_reader.items())
    return text, seen[0]["visible_n"]


def _least(phases: list[dict], field: str) -> int | None:
    values = [int(p[field]) for p in phases if p.get(field) is not None]
    return min(values) if values else None


def writes_phases(rows: list[dict]) -> list[dict]:
    out = []
    for (store, phase), phases in _group(_kind(rows, "phase"), ("store", "phase")).items():
        recall, low, high = _spread([float(np.mean(p["recall_per_query"])) for p in phases])
        p50, p50_low, p50_high = _spread([percentile(p["latencies_ms"], 0.5, 1)
                                          for p in phases if p.get("latencies_ms")])
        crossed, crossed_n = _cross_process(rows, store) if phase == "inserted" else (None, None)
        info = [p.get("info") or {} for p in phases]
        out.append({"store": store, "phase": phase, "repeats": len(phases), "recall": recall,
                    "recall_min": low, "recall_max": high,
                    "filtered_recall": _mid([float(np.mean(p["filtered_recall_per_query"]))
                                             for p in phases]),
                    "filtered_violations": sum(p["filtered_violations"] for p in phases),
                    "new_row_recall": _mid([p.get("new_row_recall") for p in phases]),
                    "lookup_ok": _least(phases, "lookup_ok"),
                    "exact_ok": _least(phases, "exact_ok"),
                    "approx_ok": _least(phases, "approx_ok"),
                    "visible_n": phases[0].get("visible_n"),
                    "ghosts": sum(p.get("ghosts", 0) + p.get("lookup_ghosts", 0) for p in phases),
                    "count_ok": all(p["count"] == p["count_expected"] for p in phases),
                    "write_s": _mid([p.get("write_s") for p in phases]),
                    "maintain_s": _mid([p.get("maintain_s") for p in phases]),
                    "build_s": _mid([p.get("build_s") for p in phases]),
                    "p50_ms": p50, "p50_ms_min": p50_low, "p50_ms_max": p50_high,
                    "unindexed_rows": _mid([i.get("unindexed_rows") for i in info]),
                    "flat_node": next(((p.get("plan") or {}).get("flat_node")
                                       for p in phases if (p.get("plan") or {}).get("flat_node")),
                                      None),
                    "segments": _mid([i.get("segments") for i in info]),
                    "cross_process_lookup": crossed, "cross_process_n": crossed_n,
                    "errors": sum(p.get("errors", 0) for p in phases), **_loads(phases)})
    return out


def writes_pairs(rows: list[dict]) -> list[dict]:
    """Per store, measure and repeat: deleted_maintained against rebuilt, question by
    question. Equivalent only if every repeat's interval is inside the margin."""
    phases = _kind(rows, "phase")
    out = []
    for store in sorted({p["store"] for p in phases}):
        mine = [p for p in phases if p["store"] == store]
        for measure, field in PAIR_MEASURES:
            pairs = []
            for repeat in sorted({p["repeat"] for p in mine}):
                a = [p for p in mine if p["repeat"] == repeat and p["phase"] == "deleted_maintained"]
                b = [p for p in mine if p["repeat"] == repeat and p["phase"] == "rebuilt"]
                if a and b:
                    pairs.append({"store": store, "measure": measure, "repeat": repeat,
                                  "a": "deleted_maintained", "b": "rebuilt",
                                  **paired_row(a[0][field], b[0][field])})
            rebuilt = [p["mean_b"] for p in pairs]
            same = equivalent([(p["low"], p["high"]) for p in pairs])
            out += [{**p, "rebuilt_min": min(rebuilt), "rebuilt_max": max(rebuilt),
                     "maintained_mean": float(np.mean([q["mean_a"] for q in pairs])),
                     "equivalent_all_repeats": same} for p in pairs]
    return out


def _calibration(cell: dict) -> bool:
    """The null and floor cells measure the generator and the round trip, not a store."""
    return cell["store"] == "null" or cell["variant"] in CALIBRATION_VARIANTS


def _reportable(cells: list[dict]) -> bool:
    """A store's cells, each quiet, error free and with a measured generator ratio
    below the limit; a cell without the ratio has nothing that rules out the generator."""
    return all(not _calibration(c) and c.get("quiet") is True and c.get("errors", 0) == 0
               and c.get("generator_ratio") is not None
               and c["generator_ratio"] <= GENERATOR_RATIO_MAX for c in cells)


def _reportable_mixed(rows: list[dict]) -> bool:
    return all(r.get("quiet") is True and r.get("errors", 0) == 0
               and r.get("writer_errors", 0) == 0 for r in rows)


def _scaling(cell: dict, cells: list[dict]) -> float | None:
    one = [c for c in cells if (c["store"], c["variant"], c["client_kind"], c["round"], c["clients"])
           == (cell["store"], cell["variant"], cell["client_kind"], cell["round"], 1)]
    if not one or not one[0]["qps"]:
        return None
    return cell["qps"] / (cell["clients"] * one[0]["qps"])


def concurrency(rows: list[dict]) -> list[dict]:
    cells = _kind(rows, "cell")
    skipped = len([r for r in _kind(rows, "round") if r.get("status") == "skipped"])
    out = []
    keys = ("store", "variant", "client_kind", "clients", "sweep")
    for (store, variant, kind, clients, sweep), group in _group(cells, keys).items():
        qps, low, high = _spread([c["qps"] for c in group])
        limiters = Counter(c["limiter"] for c in group)
        out.append({"store": store, "variant": variant, "client_kind": kind, "clients": clients,
                    "sweep": sweep, "calibration": _calibration(group[0]),
                    "rounds_passed": len(group), "rounds_skipped": skipped,
                    "qps": qps, "qps_min": low, "qps_max": high,
                    "scaling": _mid([_scaling(c, cells) for c in group]),
                    "p50_ms": _mid([c["p50_ms"] for c in group]),
                    "p95_ms": _mid([c["p95_ms"] for c in group]),
                    "p99_ms": _mid([c["p99_ms"] for c in group]),
                    "n_min": min(c["queries"] for c in group),
                    "recall": _mid([c.get("recall") for c in group]),
                    "errors": sum(c["errors"] for c in group),
                    **{f: _mid([c.get(f) for c in group])
                       for f in ("client_cores", "vm_cores", "containers_cores", "other_cores",
                                 "generator_ratio", "rpc_ratio", "thread_over_process")},
                    "limiter": limiters.most_common(1)[0][0],
                    "limiter_rounds_agree": len(limiters) == 1,
                    "quiet": all(c.get("quiet") is True for c in group),
                    "reportable": _reportable(group),
                    "load1_max": max(c.get("load1_end") or 0.0 for c in group)})
    return out


def _alone(mixed_row: dict, cells: list[dict]) -> float | None:
    """The p95 of the same store and variant read by as many process clients in the
    same round, with no writer: the read-only target's own cell, not a sweep or a
    calibration cell."""
    same = [c["p95_ms"] for c in cells
            if (c["store"], c["variant"], c["round"], c["clients"], c["client_kind"])
            == (mixed_row["store"], mixed_row["variant"], mixed_row["round"],
                mixed_row["readers"], "process")
            and not c.get("sweep") and not _calibration(c)]
    return same[0] if same else None


def mixed(rows: list[dict]) -> list[dict]:
    cells = _kind(rows, "cell")
    out = []
    keys = ("store", "journal", "consistency", "readers")
    for (store, journal, consistency, readers), group in _group(_kind(rows, "mixed"),
                                                                keys).items():
        out.append({"store": store, "journal": journal, "consistency": consistency,
                    "readers": readers, "rounds_passed": len(group),
                    "reader_qps": _mid([g["qps"] for g in group]),
                    "reader_p95_ms": _mid([g["p95_ms"] for g in group]),
                    "reader_p95_ms_alone": _mid([_alone(g, cells) for g in group]),
                    "writer_rows_per_s": _mid([g["writer_rows_per_s"] for g in group]),
                    "writer_window_s": _mid([g.get("writer_window_s") for g in group]),
                    "writer_errors": sum(g["writer_errors"] for g in group),
                    "reader_errors": sum(g["errors"] for g in group),
                    "updates_seen": _mid([g["updates_seen"] for g in group]),
                    "probes": _mid([g["probes"] for g in group]),
                    "quiet": all(g.get("quiet") is True for g in group),
                    "reportable": _reportable_mixed(group)})
    return out


def _stamped(rows: list[dict], tables: dict[str, list[dict]]) -> dict[str, list[dict]]:
    if not rows:
        return {name: [] for name in tables}
    made = same_code(rows)
    return {name: [{**row, **made} for row in table] for name, table in tables.items()}


def ops_tables(write_rows: list[dict], conc_rows: list[dict],
               busy_rows: list[dict]) -> dict[str, list[dict]]:
    """Every table of this module; each file's tables carry that file's stamp."""
    return {**_stamped(write_rows, {"writes_throughput": writes_throughput(write_rows),
                                    "writes_phases": writes_phases(write_rows),
                                    "writes_pairs": writes_pairs(write_rows)}),
            **_stamped(conc_rows, {"concurrency": concurrency(conc_rows),
                                   "mixed": mixed(conc_rows)}),
            **_stamped(busy_rows, {"concurrency_busy": concurrency(busy_rows),
                                   "mixed_busy": mixed(busy_rows)})}


def _read(name: str) -> list[dict]:
    return read_rows(SLUG, name) if raw_path(SLUG, name).exists() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=["S", "L", "XL"], default="XL")
    args = parser.parse_args()
    files = {name: _read(f"{name}__{args.size}")
             for name in ("writes", "concurrency", "concurrency_busy")}
    for name, rows in files.items():
        print(f"{name}__{args.size}: {len(rows)} rows", flush=True)
    if not any(files.values()):
        raise SystemExit("no writes or concurrency rows; run the runners first")
    try:
        tables = ops_tables(files["writes"], files["concurrency"], files["concurrency_busy"])
    except ValueError as error:
        raise SystemExit(f"lrr.next.store_ops.summary_ops: {error}") from None
    for name, table in tables.items():
        path = write_table(SLUG, name, table)
        print(f"table {name}: {len(table)} rows {path or '(none written)'}", flush=True)


if __name__ == "__main__":
    main()

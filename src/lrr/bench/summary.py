"""Turn the raw storage-benchmark rows into one table per kind.

    python -m lrr.bench.summary      # writes results/summary/bench_{vectors,lexical,graph}.csv
                                     # and results/summary/ann_probe.csv

A row is one store at one size with one search setting. Times are medians over
the repeats, with the lowest and highest repeat beside them, so the spread is
visible next to every number. Query latencies exist only for queries that
answered: `raised` counts those that did not and `latencies_per_round_min` how
many latencies the thinnest round kept. Sizes on disk are medians over the builds: the
settled size, and the size read right after build() returned with its largest
value beside it. `size_scope` says what each store's size covers. `load1_build_max`
is the highest load read just before a build started, the only load reading that
can show a build timed while something else ran.

Every row names the code that wrote its file (`code`, `commit`). A file from before
row format 2 is refused rather than read with guesses, and so are files of one
table written by different code, since a rerun of one size after a fix would
otherwise sit beside the old sizes without a sign.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import median

from lrr.bench.harness import FORMAT
from lrr.corpus import ROOT
from lrr.stats import percentile
from lrr.store import read_rows

RAW = ROOT / "results" / "raw" / "bench"
OUT = ROOT / "results" / "summary"
KINDS = ("vectors", "lexical", "graph")
SIZES = ("S", "L", "XL")
COLUMNS = ("kind", "size", "items", "store", "variant", "builds", "parse_s", "parse_s_min",
           "parse_s_max", "build_s", "build_s_min", "build_s_max", "allocated_mb", "apparent_mb", "allocated_first_mb",
           "allocated_first_max_mb", "txlog_mb", "segments_mb", "wal_mb", "info_changed",
           "size_scope", "rounds", "queries_per_round", "latencies_per_round_min", "raised",
           "p50_ms", "p50_ms_min", "p50_ms_max", "p95_ms", "floor_p50_ms", "floor_p50_ms_min", "quality",
           "quality_min", "quality_max", "quality_timed", "worst_query_quality", "task_quality",
           "task_quality_min", "task_quality_max", "task_quality_timed", "errors", "load1_min", "load1_max",
           "load1_build_max", "index", "code", "commit")
# What a store says about itself that, if it differs between the reading right after
# build() and the settled one, means the data changed and not only working files.
WATCHED = ("status", "segments", "indexed_vectors")
PROBE_COLUMNS = ("size", "store", "variant", "queries", "builds", "n", "recall@10",
                 "recall@10_min", "recall@10_max", "queries_with_full_recall",
                 "evidence_recall@10", "evidence_recall@10_min", "evidence_recall@10_max",
                 "evidence_recall@10_exact", "segments_min", "segments_max", "segments_seen",
                 "errors", "seed", "held_out_hash", "code", "commit")


def _read(path: Path) -> list[dict]:
    """The rows of one raw file, refused when any was written before row format 2:
    such rows lack fields the summary needs and were measured by older code."""
    records = read_rows(path)
    old = sum(r.get("format") != FORMAT or "code" not in r for r in records)
    if old:
        size = path.stem.split("__")[-1]
        raise ValueError(f"{path}: {old} of {len(records)} rows were written before row "
                         f"format {FORMAT} (no 'format': {FORMAT} or no 'code'); delete it "
                         f"or rerun size {size}")
    return records


def _stamp(path: Path, records: list[dict]) -> dict[str, str]:
    """The code and commit that wrote a file. One run writes one file, so a file that
    names two codes was pieced together and is refused."""
    codes = list(dict.fromkeys(str(r["code"]) for r in records))
    if len(codes) > 1:
        raise ValueError(f"{path}: rows from different code ({', '.join(codes)}); "
                         f"delete it or rerun size {path.stem.split('__')[-1]}")
    return {"code": codes[0] if codes else "",
            "commit": "|".join(dict.fromkeys(str(r.get("commit")) for r in records))}


def _combine(table: str, by_file: dict[Path, list[dict]]) -> list[dict]:
    """The rows of every size in one list, refused when the sizes were measured by
    different code."""
    codes = {path: {row["code"] for row in rows} for path, rows in by_file.items() if rows}
    if len(set().union(*codes.values())) > 1:
        names = "; ".join(f"{path.name} has code {' '.join(sorted(found))}"
                          for path, found in codes.items())
        raise ValueError(f"{table}: files written by different code cannot share one "
                         f"table: {names}; rerun the older sizes or delete their files")
    return [row for rows in by_file.values() for row in rows]


def _raw_files(prefix: str) -> list[Path]:
    return [path for size in SIZES for path in [RAW / f"{prefix}__{size}.jsonl"]
            if path.exists()]


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> Path | None:
    """Write the table, or remove the one left from an earlier run when there are no
    rows: an old table would otherwise be read as the result of this one."""
    if not rows:
        if path.exists():
            path.unlink()
            print(f"no raw rows: removed the stale {path}")
        return None
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def _spread(values: list[float], name: str) -> dict[str, float | None]:
    """Median, lowest and highest of `values` under `name`, `name_min` and `name_max`."""
    if not values:
        return {name: None, f"{name}_min": None, f"{name}_max": None}
    return {name: _round(median(values), 4), f"{name}_min": _round(min(values), 4),
            f"{name}_max": _round(max(values), 4)}


def _per_build(builds: list[dict], key: str, variant: str) -> list[float]:
    """One value per build. An approximate index is rebuilt differently every time, so
    the builds are the repeats that matter; the measured rounds all query the last
    build and only repeat its value."""
    return [b[key][variant] for b in builds if b.get(key, {}).get(variant) is not None]


def _timed(last: dict, key: str, variant: str) -> float | None:
    """The value the last build recorded, or None where it has none. Every latency
    round queries the last build, so this is the recall of the build that was timed,
    while the median beside it may come from another build."""
    return _round(last.get(key, {}).get(variant), 4)


def _parse_times(build: dict) -> list[float]:
    """Every parse time a graph file recorded; other kinds have none."""
    return list(build.get("parse_s", []))


def _raised(rounds: list[dict]) -> int | None:
    """Queries that raised in the measured rounds. They have no latency, so p50 and
    p95 leave them out; None where no round was measured."""
    if not rounds:
        return None
    return sum(n for r in rounds for n in r["failures"].values())


def _mb(values: list[int]) -> float | None:
    return _round(median(values) / 1e6, 2) if values else None


def _sizes(builds: list[dict]) -> dict[str, float | None]:
    """Medians over the builds. The first reading is the one taken right after build()
    returned."""
    settled = [b["bytes"] for b in builds]
    first = [b["bytes_first"]["allocated"] for b in builds]

    def part(key: str) -> float | None:
        return _mb([s[key] for s in settled if key in s])

    return {"allocated_mb": part("allocated"), "apparent_mb": part("apparent"),
            "allocated_first_mb": _mb(first),
            "allocated_first_max_mb": _round(max(first) / 1e6, 2) if first else None,
            "txlog_mb": part("transaction_logs_allocated"),
            "segments_mb": part("segments_allocated"), "wal_mb": part("wal_allocated")}


def _info_changed(builds: list[dict]) -> bool | None:
    """Whether status, segment count or indexed vectors differed between the two
    readings in any build; None where the store reports none of them."""
    pairs = [(b["info_first"], b.get("info", {})) for b in builds]
    watched = [(f, s) for f, s in pairs if any(k in f or k in s for k in WATCHED)]
    if not watched:
        return None
    return any(f.get(k) != s.get(k) for f, s in watched for k in WATCHED)


def _short_plan(lines: list[str]) -> str:
    """The plan's nodes without their costs: 'Limit > Index Scan using x on y'."""
    nodes = [line.strip() for i, line in enumerate(lines)
             if i == 0 or line.strip().startswith("->")]
    return " > ".join(n.removeprefix("->").strip().split("  (cost")[0] for n in nodes)


def _index_text(info: dict, variant: str) -> str:
    """What the store says about its index, for this search setting where it differs."""
    plans = info.get("plans", {})
    if variant in plans:
        return _short_plan(plans[variant])
    if "index" not in info and "segments" in info:
        return (f"status {info.get('status')}, {info['segments']} segments, "
                f"{info.get('indexed_vectors')} vectors indexed")
    text = str(info.get("index", ""))
    if "ivf_partitions" in info:
        text += f"; IVF partitions {info['ivf_partitions']}"
    return text


def summarise_file(path: Path) -> list[dict]:
    kind, size = path.stem.split("__")
    records = _read(path)
    stamp = _stamp(path, records)
    stores = list(dict.fromkeys(r["store"] for r in records))
    out = []
    for store in stores:
        mine = [r for r in records if r["store"] == store]
        builds = [r for r in mine if r["kind"] == "build"]
        floors = [percentile(r["latencies_ms"], 0.5) for r in mine if r["kind"] == "floor"]
        times = [b["build_s"] for b in builds]
        last = builds[-1] if builds else {}
        # The builds check the settings in the store's own order; the rounds rotate it,
        # so the table follows the builds and the first round's order does not matter.
        variants = list(dict.fromkeys([*last.get("quality", {}), *(
            r["variant"] for r in mine if r["kind"] == "latency")]))
        for variant in variants:
            rounds = [r for r in mine if r["kind"] == "latency" and r["variant"] == variant]
            p50 = [percentile(r["latencies_ms"], 0.5) for r in rounds if r["latencies_ms"]]
            p95 = [percentile(r["latencies_ms"], 0.95) for r in rounds if r["latencies_ms"]]
            worst = [r["min_quality"] for r in rounds if r["min_quality"] is not None]
            loads = [r["load1"] for r in [*builds, *rounds]]
            info = last.get("info", {})
            out.append({
                "kind": kind, "size": size,
                "items": last.get("rows", last.get("notes")), "store": store, "variant": variant,
                "builds": len(builds), **_spread(_parse_times(last), "parse_s"),
                "build_s": _round(median(times), 4) if times else None,
                "build_s_min": _round(min(times), 4) if times else None,
                "build_s_max": _round(max(times), 4) if times else None,
                **_sizes(builds), "info_changed": _info_changed(builds),
                "size_scope": info.get("size_scope", ""),
                "rounds": len(rounds),
                # queries issued; a query that raised has no latency and shows in errors
                "queries_per_round": rounds[0].get("queries", len(rounds[0]["latencies_ms"]))
                if rounds else 0,
                # p50/p95 cover these latencies only: fewer than queries_per_round
                # where a query raised, which `raised` counts
                "latencies_per_round_min": min(len(r["latencies_ms"]) for r in rounds)
                if rounds else None,
                "raised": _raised(rounds),
                "p50_ms": _round(median(p50), 3) if p50 else None,
                "p50_ms_min": _round(min(p50), 3) if p50 else None,
                "p50_ms_max": _round(max(p50), 3) if p50 else None,
                "p95_ms": _round(median(p95), 3) if p95 else None,
                "floor_p50_ms": _round(median(floors), 3) if floors else None,
                "floor_p50_ms_min": _round(min(floors), 3) if floors else None,
                **_spread(_per_build(builds, "quality", variant), "quality"),
                "quality_timed": _timed(last, "quality", variant),
                "worst_query_quality": _round(min(worst), 4) if worst else None,
                **_spread(_per_build(builds, "task_quality", variant), "task_quality"),
                "task_quality_timed": _timed(last, "task_quality", variant),
                "errors": sum(r["errors"] for r in rounds)
                + sum(b.get("errors", {}).get(variant, 0) for b in builds),
                "load1_min": min(loads) if loads else None,
                "load1_max": max(loads) if loads else None,
                "load1_build_max": max(b["load1_before"] for b in builds) if builds else None,
                "index": _index_text(info, variant), **stamp,
            })
    return out


def write(kind: str) -> Path | None:
    rows = _combine(kind, {path: summarise_file(path) for path in _raw_files(kind)})
    return _write_csv(OUT / f"bench_{kind}.csv", COLUMNS, rows)


def _probe_row(mine: list[dict], stamp: dict[str, str]) -> dict:
    """One store, setting and kind of query over the probe's builds."""
    first = mine[0]
    evidence = [r["evidence_recall@10"] for r in mine if r.get("evidence_recall@10") is not None]
    exact = [r["evidence_recall@10_exact"] for r in mine
             if r.get("evidence_recall@10_exact") is not None]
    # Every probe row names its segment counts; pgvector's are None, since it has none.
    seen = sorted({s for r in mine for s in (r["segments"], r["segments_after"])
                   if s is not None})
    return {"size": first["size"], "store": first["store"], "variant": first["variant"],
            "queries": first["queries"], "builds": len({r["build"] for r in mine}),
            "n": first["n"], **_spread([r["recall@10"] for r in mine], "recall@10"),
            "queries_with_full_recall": median(r["queries_with_full_recall"] for r in mine),
            **_spread(evidence, "evidence_recall@10"),
            "evidence_recall@10_exact": _round(median(exact), 4) if exact else None,
            "segments_min": min(seen) if seen else None,
            "segments_max": max(seen) if seen else None,
            "segments_seen": " ".join(str(s) for s in seen),
            "errors": sum(r["errors"] for r in mine), "seed": first["seed"],
            "held_out_hash": " ".join(dict.fromkeys(str(r["held_out_hash"]) for r in mine)),
            **stamp}


def summarise_probe(path: Path) -> list[dict]:
    """The recall probe: median, lowest and highest over the builds, per store, search
    setting and kind of query. The segment counts are every count read right after a
    build or after its queries."""
    records = _read(path)
    stamp = _stamp(path, records)
    keys = list(dict.fromkeys((r["store"], r["variant"], r["queries"]) for r in records))
    return [_probe_row([r for r in records if (r["store"], r["variant"], r["queries"]) == key],
                       stamp) for key in keys]


def write_probe() -> Path | None:
    rows = _combine("ann_probe", {path: summarise_probe(path) for path in _raw_files("ann_probe")})
    return _write_csv(OUT / "ann_probe.csv", PROBE_COLUMNS, rows)


def main() -> None:
    for kind in KINDS:
        print(write(kind) or f"no raw rows for {kind}")
    print(write_probe() or "no raw rows for the ANN probe")


if __name__ == "__main__":
    main()

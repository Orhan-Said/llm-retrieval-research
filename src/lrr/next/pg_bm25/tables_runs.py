"""The tables that describe the runs rather than the rankings: timings with what limits
them, the checks, the reproduction of the published rows, and the engines with their
versions and licences.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from statistics import median

import numpy as np

from lrr.bench.summary import summarise_file
from lrr.corpus import ROOT
from lrr.next import common
from lrr.next.pg_bm25.explain import limiter
from lrr.next.pg_bm25.settings import LICENCES, PINNED, SLUG
from lrr.store import read_rows

PUBLISHED_BENCH = ROOT / "results" / "raw" / "bench"
MB = 1e6


def _median(values: list[float]) -> float | None:
    return median(values) if values else None


def timing_rows(path: Path, raw: list[dict], explained: list[dict]) -> list[dict]:
    """`lrr.bench.summary.summarise_file` of one timed file, with the index sizes of the
    last build, the noise of the rounds, and the EXPLAIN medians and limiter."""
    out = []
    for row in summarise_file(path):
        store, variant = row["store"], row["variant"]
        builds = [r for r in raw if r["kind"] == "build" and r["store"] == store]
        info = builds[-1]["info"] if builds else {}
        rounds = [r for r in raw if r["kind"] == "latency" and r["store"] == store
                  and r["variant"] == variant]
        mine = [e for e in explained if e["store"] == store and e["variant"] == variant]
        exec_ms = _median([e["execution_ms"] for e in mine if e["execution_ms"] is not None])
        bm25 = _median([e["bm25_share"] for e in mine if e.get("bm25_share") is not None])
        vector = _median([e["vector_share"] for e in mine if e.get("vector_share") is not None])
        workers = _median([e["workers_launched"] for e in mine])
        live, index = info.get("live_bytes"), info.get("index_bytes")
        cpu = [r["cpu_other"] for r in rounds if r.get("cpu_other") is not None]
        # A store that reports no index size (FTS5, the in-process hybrid) gets None,
        # so a missing size cannot read as an index of 0 MB.
        out.append({**row, "index_mb": round(index / MB, 3) if index is not None else None,
                    "live_mb": round(live / MB, 3) if live is not None else None,
                    "segments": info.get("segments"),
                    "hnsw_mb": round(info.get("hnsw_index_bytes", 0) / MB, 3),
                    "cpu_other_min": min(cpu) if cpu else None,
                    "cpu_other_max": max(cpu) if cpu else None,
                    "explained": len(mine), "exec_ms": exec_ms, "bm25_share": bm25,
                    "vector_share": vector, "workers": workers,
                    "limiter": limiter(row["p50_ms"], row["floor_p50_ms"], exec_ms, bm25,
                                       vector, workers)
                    if row["p50_ms"] is not None and mine else None})
    return out


def check_rows(checks: list[dict]) -> list[dict]:
    return [{"size": c["size"], "part": c["part"], "check": c["check"], "store": c["store"],
             "variant": c["variant"], "passed": bool(c["passed"]),
             "failed": len(c["failed_ids"]), "failed_ids": " ".join(c["failed_ids"][:12]),
             "detail": c["detail"], "code": c["code"], "commit": c["commit"]} for c in checks]


def _published_rows(rows: list[dict]) -> list[dict]:
    """Ranking rows in the published rows' terms: the first 10 notes as `docs`."""
    return [{"id": r["id"], "docs": r["notes"], "recall@5": r["recall@5"], "mrr": r["mrr"]}
            for r in rows if r["answerable"]]


def reproduce_rows(raw: list[dict], rankings: list[dict],
                   published: Callable[[str, str], list[dict]] = common.published) -> list[dict]:
    """The re-run of the published methods (raw rows), and this follow-up's own FTS5,
    study hybrid and ts_rank stores held against the published rows."""
    out = [{k: v for k, v in r.items() if k not in ("at", "load1")} for r in raw]
    sizes = sorted({r["size"] for r in rankings})
    for size in sizes:
        for store, variant, method in (("sqlite-fts5", "bm25", "bm25"),
                                       ("study-hybrid", "terms", "hybrid")):
            mine = [r for r in rankings if (r["size"], r["store"], r["variant"])
                    == (size, store, variant)]
            if mine:
                out.append({"size": size, "method": method, "source": f"{store}/{variant}",
                            **common.reproduce_row(published(f"vault-{size}", method),
                                                   _published_rows(mine),
                                                   ("docs", "recall@5", "mrr"))})
        ts = [r["recall@5"] for r in rankings if (r["size"], r["store"], r["variant"])
              == (size, "postgres-fts", "ts_rank") and r["answerable"]]
        bench = [r for r in read_rows(PUBLISHED_BENCH / f"lexical__{size}.jsonl")
                 if r.get("kind") == "build" and r.get("store") == "postgres-fts"]
        if ts and bench:
            values = sorted({r["quality"]["ts_rank"] for r in bench})
            # np.mean over the questions in file order, as `harness.query_pass` takes
            # it, so that equal recalls give an equal float and the check can be exact.
            rerun = float(np.mean(ts))
            out.append({"size": size, "method": "ts_rank", "source": "postgres-fts/ts_rank",
                        "compared": len(ts), "published_mean": values[-1],
                        "published_values": len(values), "rerun_mean": rerun,
                        "max_abs_diff": abs(rerun - values[-1]),
                        "reproduces": len(values) == 1 and rerun == values[0],
                        "published_code": bench[0]["code"],
                        "published_commit": bench[0]["commit"]})
    return out


ENGINES = (("sqlite", "sqlite", "SQLite FTS5", "sqlite"),
           ("textsearch", "pg_textsearch", "pg_textsearch", "pg_textsearch"),
           ("paradedb", "pg_search", "ParadeDB pg_search", "pg_search"),
           ("textsearch", "vector", "pgvector (textsearch server)", "postgres"),
           ("paradedb", "vector", "pgvector (ParadeDB server)", "postgres"))


def engine_rows(servers: list[dict]) -> list[dict]:
    """One row per engine as the running servers reported it, with the pinned version
    and the licence. pgvector is listed under PostgreSQL's licence, its own."""
    latest = {r["engine"]: r for r in servers}
    out = []
    for engine, extension, label, licence in ENGINES:
        row = latest.get(engine)
        if row is None:
            continue
        versions = row.get("versions", {})
        pinned = PINNED.get(engine, {}).get(extension)
        out.append({"engine": label, "server": engine, "extension": extension,
                    "version": versions.get(extension), "pinned": pinned,
                    "postgres": versions.get("server"),
                    "versions_match": pinned is None or versions.get(extension) == pinned,
                    "licence": LICENCES[licence], "code": row["code"], "commit": row["commit"]})
    return out


def raw_file(name: str) -> Path:
    return common.raw_path(SLUG, name)

"""Write the link_rank summary tables from the raw rows on disk.

    python -m lrr.next.link_rank.summary

Reads results/raw/next/link_rank/ (or the trial folder under LRR_NEXT_RESULTS) and
writes results/summary/next_link_rank__<table>.csv: quality, pairs, decisions,
answer_rank and sweep from the quality pass; latency and stages from the latency pass;
checks from both. It re-runs nothing, so it can be run again at any time; each table
holds one code version, and old tables are removed first so none can pass for this
run's.

It refuses, before writing anything: for the repository's results, method rows of a
code other than its own (the decision rules and constants it applies are this code's;
a trial folder only notes it), a corpus whose sweep, check,
latency or stage rows are missing (pass --no-latency when no latency pass ran), and,
for the repository's results, fewer replicates of the null simulation than NULL_REPS.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from statistics import median

from lrr.next.common import (
    REPO_RESULTS,
    paired_row,
    raw_names,
    raw_path,
    read_rows,
    remove_tables,
    run_base,
    same_code,
    table_path,
)
from lrr.next.common import write_table as write
from lrr.next.link_rank.settings import ALIAS, EMBEDDER, METHODS, NOT_ALIAS, NULL_REPS, SLUG
from lrr.next.link_rank.tables import (
    DECIMALS,
    SIZES,
    Runs,
    answer_rank_table,
    decisions_table,
    paired_values,
    pairs_table,
    quality_table,
    rounded,
)
from lrr.retrieval.latency import round_stats

SWEEP_GROUPS = ("all", ALIAS, NOT_ALIAS)


def load_runs() -> Runs:
    """Method rows by corpus and method; a corpus with some files but not all is an
    error, one with none is left out."""
    runs = {}
    for corpus in SIZES:
        found = {m: read_rows(SLUG, f"{corpus}__{m}__{EMBEDDER}") for m in METHODS}
        present = [m for m, rows in found.items() if rows]
        if present and len(present) < len(METHODS):
            raise FileNotFoundError(f"{corpus}: rows for {', '.join(present)} only")
        if present:
            runs[corpus] = found
    return runs


def sweep_table(runs: Runs) -> list[dict]:
    """Every sweep cell against graph_expand, and the context cells against
    link_context too, on all, alias and not-alias questions."""
    out = []
    for corpus, methods in runs.items():
        cells: dict[str, list[dict]] = {}
        for row in read_rows(SLUG, f"{corpus}__sweep__{EMBEDDER}"):
            cells.setdefault(row["method"], []).append(row)
        for name, rows in cells.items():
            first = rows[0]
            baselines = ("graph_expand",) + (
                ("link_context",) if first["scores"] == "context" else ())
            for baseline in baselines:
                made = same_code(rows, methods[baseline])
                for group in SWEEP_GROUPS:
                    x, y, _ = paired_values(rows, methods[baseline], group, "recall@5")
                    if not x:
                        continue
                    pair = paired_row(x, y)
                    out.append(rounded({
                        "corpus": corpus, "method": name, "scores": first["scores"],
                        "top": first["top"], "beta": first["beta"],
                        "primary": first["primary"], "baseline": baseline,
                        "questions": group, "n": pair["n"], "recall@5": pair["mean_a"],
                        "diff": pair["diff"], "low": pair["low"], "high": pair["high"],
                        "p": pair["p"], "differing": pair["differing"],
                        "ahead": pair["ahead"], "behind": pair["behind"], **made}))
    return out


def _spread(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return (round(median(values), DECIMALS), round(min(values), DECIMALS),
            round(max(values), DECIMALS))


def _per_round(ratios: Mapping[int, list[float]]) -> list[float]:
    """Median over questions within each round."""
    return [median(v) for _, v in sorted(ratios.items()) if v]


def latency_table(rows: list[dict]) -> list[dict]:
    """`round_stats` per method, with the per-question ratio to graph_expand: the
    median over questions within a round, then median and range over rounds."""
    times = {(r["method"], r["round"]): dict(zip(r["ids"], r["latencies_ms"], strict=True))
             for r in rows}
    made = same_code(rows)
    out = []
    for line in round_stats(rows):
        ratios: dict[int, list[float]] = {}
        for (method, round_), mine in times.items():
            if method != line["method"]:
                continue
            ge = times.get(("graph_expand", round_), {})
            ratios[round_] = [mine[i] / ge[i] for i in mine
                              if mine[i] is not None and ge.get(i)]
        mid, low, high = _spread(_per_round(ratios))
        out.append({**line, "ratio_to_graph_expand": mid, "ratio_min": low,
                    "ratio_max": high, **made})
    return out


def stages_table(latency_rows: list[dict], stages: list[dict],
                 quality: Mapping[str, Sequence[Mapping]]) -> list[dict]:
    """Per method with stage times: the share of a query spent in the reranker and in
    building the context, and its rerank time against link_bonus's on the same
    question and round (median over questions, then median and range over rounds)."""
    total = {(r["method"], r["round"], i): t for r in latency_rows
             for i, t in zip(r["ids"], r["latencies_ms"], strict=True)}
    kept = [s for s in stages if s["round"] > 0 and s["ms"]]
    bonus = {(s["round"], s["id"]): s["ms"]["rerank"] for s in kept
             if s["method"] == "link_bonus"}
    sampled = set(latency_rows[0]["ids"]) if latency_rows else set()
    made = same_code(latency_rows, stages)
    out = []
    for method in dict.fromkeys(s["method"] for s in kept):
        rerank: dict[int, list[float]] = {}
        context: dict[int, list[float]] = {}
        ratio: dict[int, list[float]] = {}
        for s in (s for s in kept if s["method"] == method):
            whole = total.get((method, s["round"], s["id"]))
            if whole:
                rerank.setdefault(s["round"], []).append(s["ms"]["rerank"] / whole)
                context.setdefault(s["round"], []).append(s["ms"]["context"] / whole)
            if bonus.get((s["round"], s["id"])):
                ratio.setdefault(s["round"], []).append(
                    s["ms"]["rerank"] / bonus[(s["round"], s["id"])])
        tokens = [r["reranker_tokens"] for r in quality.get(method, []) if r["id"] in sampled]
        r_mid, r_low, r_high = _spread(_per_round(rerank))
        c_mid, c_low, c_high = _spread(_per_round(context))
        q_mid, q_low, q_high = _spread(_per_round(ratio))
        out.append({"corpus": latency_rows[0]["corpus"], "method": method,
                    "rerank_share": r_mid, "rerank_share_min": r_low,
                    "rerank_share_max": r_high, "context_share": c_mid,
                    "context_share_min": c_low, "context_share_max": c_high,
                    "rerank_ratio_to_link_bonus": q_mid, "ratio_min": q_low,
                    "ratio_max": q_high,
                    "reranker_tokens_median": median(tokens) if tokens else None, **made})
    return out


CHECK_COLUMNS = ("check", "corpus", "method", "n", "passed", "differing_ids", "value",
                 "published_code", "published_commit")


def checks_table() -> list[dict]:
    """Every check row of every corpus, the named columns first and code last."""
    rows = [row for name in raw_names(SLUG, "checks") for row in read_rows(SLUG, name)]
    out = []
    for row in rows:
        named = {**row, "differing_ids": row["differing"]}
        rest = {k: v for k, v in row.items()
                if k not in (*CHECK_COLUMNS, "differing", "code", "commit")}
        out.append({**{k: named.get(k) for k in CHECK_COLUMNS}, **rest,
                    "code": row["code"], "commit": row["commit"]})
    return out


def require_inputs(runs: Runs, latency: bool) -> None:
    """The rows a summary of these runs needs besides the method rows, and the code:
    a table built from a part of them would read as complete."""
    if not runs:
        raise FileNotFoundError("no method rows; run --stages quality first")
    made = same_code(*(rows for methods in runs.values() for rows in methods.values()))
    now = run_base()["code"]
    if made["code"] != now:
        # A trial folder takes anything, as `refuse_dirty` does: on a shared checkout
        # other uncommitted files change the digest between two processes.
        if table_path(SLUG, "decisions").is_relative_to(REPO_RESULTS):
            raise ValueError(f"method rows are of code {made['code']}, this is {now}; "
                             "summarize at the code that wrote them")
        print(f"trial: method rows are of code {made['code']}, this is {now}", flush=True)
    for corpus in runs:
        names = [f"{corpus}__sweep__{EMBEDDER}", f"checks__{corpus}"]
        if latency:
            names += [f"checks_latency__{corpus}", f"latency__{corpus}__{EMBEDDER}",
                      f"stages__{corpus}__{EMBEDDER}"]
        missing = [name for name in names if not raw_path(SLUG, name).exists()]
        if missing:
            raise FileNotFoundError(f"{corpus}: no rows in {', '.join(missing)}; run its "
                                    "derive or latency stage, or pass --no-latency")


def build(reps: int, latency: bool = True) -> dict[str, list[dict]]:
    runs = load_runs()
    require_inputs(runs, latency)
    pairs = pairs_table(runs)
    tables = {"quality": quality_table(runs), "pairs": pairs,
              "decisions": decisions_table(pairs, runs, reps),
              "answer_rank": answer_rank_table(runs), "sweep": sweep_table(runs),
              "latency": [], "stages": [], "checks": checks_table()}
    for corpus in runs if latency else ():
        timed = read_rows(SLUG, f"latency__{corpus}__{EMBEDDER}")
        stages = read_rows(SLUG, f"stages__{corpus}__{EMBEDDER}")
        tables["latency"] += latency_table(timed)
        tables["stages"] += stages_table(timed, stages, runs[corpus])
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=NULL_REPS,
                        help="replicates of the null churn simulation (a trial may use fewer)")
    parser.add_argument("--no-latency", action="store_true",
                        help="no latency pass ran: leave the latency and stages tables out")
    args = parser.parse_args(argv)
    if args.reps != NULL_REPS and table_path(SLUG, "decisions").is_relative_to(REPO_RESULTS):
        raise ValueError(f"the results folder's decisions use {NULL_REPS} replicates of the "
                         "null simulation; set LRR_NEXT_RESULTS for a trial with fewer")
    tables = build(args.reps, not args.no_latency)
    remove_tables(SLUG)
    for name, rows in tables.items():
        path = write(SLUG, name, rows)
        print(f"summary {name}: {len(rows)} rows{f', {path}' if path else ''}", flush=True)


if __name__ == "__main__":
    main()

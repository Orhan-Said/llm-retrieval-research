"""Summary tables for the retrieval runs, with the uncertainty beside each mean.

    python -m lrr.summary      # writes results/summary/retrieval*.csv

retrieval.csv has one row per method and question group, retrieval_vs_dense.csv
compares each method with dense search, and retrieval_pairs.csv compares each step
of a pipeline with the method it adds to (PAIRS), so that a gain can be put down to
the step that made it: links over the reranker, the reranker over fusion, and so on.
retrieval_conditions.csv compares each method with itself on a larger vault or with
a smaller embedding model (CONDITIONS), on the same questions.
retrieval_contrasts.csv asks whether the lead of one method over another changed
between two conditions (lrr.summary_contrasts).

Every table names the code version (`code`) and the commits behind each row, and
files of one corpus and embedder written by different code are refused, because a
difference between two methods must not be a difference between two versions. The
checks a raw file must pass before it enters a table are in lrr.summary_checks.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import median

from lrr.corpus import ROOT
from lrr.retrieval.latency import round_stats
from lrr.stats import interval, paired_diff
from lrr.store import read_rows
from lrr.summary_checks import (
    METRICS,
    POOL_METRICS,
    POOL_SIZE,
    Runs,
    absent,
    check_code,
    check_ids,
    check_latency,
    check_method,
    check_provenance,
    made_by,
    one_code,
    pool_fields,
    require_settings,
    require_versions,
    same_code_as_quality,
    same_settings,
)

RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "summary"
PAIR_METRICS = ("recall@5", "complete@5", "recall@10", "mrr", "ndcg@10", "shown_recall@5")
BASELINE = "dense"
# Means, interval ends, differences and p keep six decimals. The report prints three,
# and a value rounded to four first is rounded twice, which moves the third decimal
# when rounding to four leaves a 5 in the fourth place: a difference of 0.06347 was
# stored as 0.0635 and printed as +0.064.
DECIMALS = 6
# (method, the method it is compared with), besides every method against BASELINE.
# Each isolates one step: fusion, the reranker, the rerank pool size, links, backlinks.
# Link expansion is also compared with every other method (bm25, hybrid, parent_doc and
# graph_ppr here, the rest above), so that a sentence saying it leads can be checked
# against each of them.
PAIRS: tuple[tuple[str, str], ...] = (
    ("hybrid", "bm25"),
    ("hybrid_rerank", "hybrid"),
    ("hybrid_rerank", "bm25"),
    ("hybrid_rerank_p80", "hybrid_rerank"),
    ("graph_expand", "hybrid_rerank"),
    ("graph_expand", "hybrid_rerank_p80"),
    ("graph_expand_outlinks", "hybrid_rerank_p80"),
    ("graph_expand", "graph_expand_outlinks"),
    ("graph_expand", "bm25"),
    ("graph_expand", "hybrid"),
    ("graph_expand", "parent_doc"),
    ("graph_expand", "graph_ppr"),
    ("graph_ppr", "hybrid"),
    ("parent_doc", "dense"),
)
# (condition, the condition it is compared with), each a corpus and an embedder: the
# same method on a larger vault against the small one, and with the smaller embedding
# model against the larger. The vault sizes are asked the same questions.
Condition = tuple[str, str]
CONDITIONS: tuple[tuple[Condition, Condition], ...] = (
    (("vault-L", "bge-base"), ("vault-S", "bge-base")),
    (("vault-XL", "bge-base"), ("vault-S", "bge-base")),
    (("vault-S", "bge-small"), ("vault-S", "bge-base")),
    (("musique", "bge-small"), ("musique", "bge-base")),
)
# Types whose subtype starts with a family ("backlink/callers"). Multi-hop subtypes
# are relation paths ("facilitator/joined"), one to a few questions each, not families.
FAMILY_TYPES = ("link-following",)


def write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_retrieval() -> Runs:
    """Rows by (corpus, embedder, method), each list sorted by question id."""
    runs: Runs = {}
    names: dict[tuple[str, str, str], str] = {}
    for path in sorted((RAW / "retrieval").glob("*.jsonl")):
        corpus, method, embedder = path.stem.split("__")
        check_method(path, corpus, method, embedder)
        rows = read_rows(path)
        check_ids(corpus, method, embedder, rows)
        require_versions(path, rows, f"lrr.run_retrieval for {corpus} {embedder}")
        require_settings(path, rows, f"lrr.run_retrieval for {corpus} {embedder}")
        absent(corpus, method, embedder, rows)
        runs[corpus, embedder, method] = sorted(rows, key=lambda r: r["id"])
        names[corpus, embedder, method] = path.name
    check_code(runs, names)
    check_provenance(runs)
    return runs


def missing_of(runs: Runs) -> dict[tuple[str, str, str], tuple[str, ...]]:
    return {(c, e, m): absent(c, m, e, rows) for (c, e, m), rows in runs.items()}


def stale_note(runs: Runs) -> str:
    """Say which files predate fields added later, instead of failing on them."""
    stale = {key: fields for key, fields in missing_of(runs).items() if fields}
    if not stale:
        return ""
    fields = ", ".join(dict.fromkeys(f for found in stale.values() for f in found))
    names = ", ".join(f"{c} {m} {e}" for c, e, m in stale)
    return (f"note: {len(stale)} of {len(runs)} retrieval files lack fields added later "
            f"({fields}). Their cells for these fields are left empty. Rerun "
            f"lrr.run_retrieval for: {names}")


def latency_table(runs: Runs) -> list[dict]:
    """Per-method latency from the interleaved rounds of `lrr.retrieval.latency`."""
    out = []
    for path in sorted((RAW / "retrieval_latency").glob("*.jsonl")):
        rows = read_rows(path)
        check_latency(path, rows, runs)
        out += [line | made_by(rows) for line in round_stats(rows)]
    return out


def group_of(row: dict) -> str:
    """The breakdown a question belongs to: its type, or its hop count where a corpus
    has a single type (every MuSiQue question is multi-hop)."""
    return row["subtype"] if row["corpus"] == "musique" else row["type"]


def family_of(row: dict) -> str | None:
    """'link-following/backlink' for a backlink question: the families of one type
    differ in what a keyword search can find, so they are reported apart."""
    subtype = row.get("subtype") or ""
    if row["type"] in FAMILY_TYPES and "/" in subtype:
        return f"{row['type']}/{subtype.split('/')[0]}"
    return None


def kinds_of(row: dict) -> list[str]:
    family = family_of(row)
    return [group_of(row)] if family is None else [group_of(row), family]


def cells(metric: str, values: list[float] | None) -> dict:
    """Mean, interval and the interval's method; empty when the file lacks the metric.
    Every retrieval metric is a share in [0, 1], so the interval is fixed to the
    bounded kind and a value outside that range is an error, not a silent switch."""
    if values is None:
        return {metric: None, f"{metric}_low": None, f"{metric}_high": None,
                f"{metric}_interval": None}
    cell = interval(values, bounded=True)
    return {metric: round(cell.mean, DECIMALS), f"{metric}_low": round(cell.low, DECIMALS),
            f"{metric}_high": round(cell.high, DECIMALS), f"{metric}_interval": cell.method}


def retrieval_table(runs: Runs) -> list[dict]:
    out = []
    missing = missing_of(runs)
    for key, rows in runs.items():
        corpus, embedder, method = key
        pooled = pool_fields(corpus, method, embedder, rows)
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            groups["all"].append(r)
            for kind in kinds_of(r):
                groups[kind].append(r)
        for kind, part in groups.items():
            line: dict = {"corpus": corpus, "embedder": embedder, "method": method,
                          "questions": kind, "n": len(part)}
            for metric in METRICS:
                values = None if metric in missing[key] else [r[metric] for r in part]
                line |= cells(metric, values)
            for metric in POOL_METRICS:
                line |= cells(metric, [r[metric] for r in part] if metric in pooled else None)
            line[POOL_SIZE] = (median(r[POOL_SIZE] for r in part) if POOL_SIZE in pooled
                               else None)
            # No latency here: the rows' seconds come from separate sequential passes
            # under different load. See latency_table.
            line["context_tokens"] = round(sum(r["context_tokens"] for r in part) / len(part))
            out.append(line | made_by(rows))
    return out


def same_questions(label: str, rows: list[dict], base: list[dict], baseline: str) -> None:
    if [r["id"] for r in rows] != [r["id"] for r in base]:
        raise ValueError(f"{label}: not the same questions as {baseline}")


def differing(mine: list[float], theirs: list[float]) -> int:
    """Questions on which two methods score differently: the pairs that carry a
    paired interval, which collapses to a point when there are none."""
    return sum(a != b for a, b in zip(mine, theirs, strict=True))


def ahead_behind(mine: list[float], theirs: list[float]) -> dict[str, int]:
    """Of the questions that differ, on how many the method scores higher and on how
    many lower, so that a mean lead can be told from a few large wins."""
    pairs = list(zip(mine, theirs, strict=True))
    return {"ahead": sum(a > b for a, b in pairs), "behind": sum(a < b for a, b in pairs)}


def retrieval_pairs(runs: Runs, baseline: str = BASELINE) -> list[dict]:
    """Each method against the baseline on the same questions, for all questions and
    each type (or hop count)."""
    out = []
    missing = missing_of(runs)
    for (corpus, embedder, method), rows in runs.items():
        base = runs.get((corpus, embedder, baseline))
        if method == baseline or base is None:
            continue
        same_questions(f"{corpus} {method}", rows, base, baseline)
        skip = {*missing[corpus, embedder, method], *missing[corpus, embedder, baseline]}
        kinds = ["all", *dict.fromkeys(group_of(r) for r in rows)]
        for kind in kinds:
            keep = [i for i, r in enumerate(rows) if kind in ("all", group_of(r))]
            for metric in (m for m in METRICS if m not in skip):
                mine, theirs = [rows[i][metric] for i in keep], [base[i][metric] for i in keep]
                diff = paired_diff(mine, theirs)
                out.append({"corpus": corpus, "embedder": embedder, "method": method,
                            "against": baseline, "questions": kind, "n": len(keep),
                            "metric": metric,
                            **{k: round(v, DECIMALS) for k, v in diff.items()},
                            "differing": differing(mine, theirs), **made_by(rows, base)})
    return out


def pairs_for(methods: Iterable[str]) -> list[tuple[str, str]]:
    """Every method against the baseline, then PAIRS; a pair whose files are not
    there is skipped, because not every method runs on every corpus."""
    present = list(methods)
    wanted = [(m, BASELINE) for m in present if m != BASELINE] + list(PAIRS)
    return [pair for pair in dict.fromkeys(wanted)
            if pair[0] in present and pair[1] in present]


def compare(key: tuple[str, str], method: str, baseline: str, rows: list[dict],
            base: list[dict], skip: set[str]) -> list[dict]:
    corpus, embedder = key
    same_questions(f"{corpus} {method}", rows, base, baseline)
    out = []
    kinds = ["all", *dict.fromkeys(k for r in rows for k in kinds_of(r))]
    for kind in kinds:
        keep = [i for i, r in enumerate(rows) if kind == "all" or kind in kinds_of(r)]
        for metric in (m for m in (*PAIR_METRICS, *POOL_METRICS) if m not in skip):
            mine, theirs = [rows[i][metric] for i in keep], [base[i][metric] for i in keep]
            diff = paired_diff(mine, theirs)
            out.append({"corpus": corpus, "embedder": embedder, "method": method,
                        "baseline": baseline, "questions": kind, "n": len(keep),
                        "metric": metric, **{k: round(v, DECIMALS) for k, v in diff.items()},
                        "differing": differing(mine, theirs), **ahead_behind(mine, theirs),
                        **made_by(rows, base)})
    return out


def method_pairs(runs: Runs) -> list[dict]:
    """Paired comparisons of PAIRS (and each method against dense), for all questions,
    each type or hop count, and each link-following family."""
    missing = missing_of(runs)
    by_set: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(dict)
    for (corpus, embedder, method), rows in runs.items():
        by_set[corpus, embedder][method] = rows
    out = []
    for key, methods in by_set.items():
        for method, baseline in pairs_for(methods):
            both = {*pool_fields(key[0], method, key[1], methods[method])} & {
                *pool_fields(key[0], baseline, key[1], methods[baseline])}
            skip = {*missing[(*key, method)], *missing[(*key, baseline)],
                    *(m for m in POOL_METRICS if m not in both)}
            out += compare(key, method, baseline, methods[method], methods[baseline], skip)
    return out


def condition_pairs(runs: Runs,
                    conditions: tuple[tuple[Condition, Condition], ...] = CONDITIONS) -> list[dict]:
    """Each method against itself under another condition, paired over the same
    questions, so that what a larger corpus or a smaller model costs is read from the
    questions that changed and not from two separate means."""
    missing = missing_of(runs)
    out = []
    for (corpus, embedder), (base_corpus, base_embedder) in conditions:
        for (c, e, method), rows in runs.items():
            base = runs.get((base_corpus, base_embedder, method))
            if (c, e) != (corpus, embedder) or base is None:
                continue
            other = f"{base_corpus} {base_embedder}"
            same_settings(f"{corpus} {embedder} and {other} {method}", rows, base)
            both = {*pool_fields(corpus, method, embedder, rows)} & {
                *pool_fields(base_corpus, method, base_embedder, base)}
            skip = {*missing[corpus, embedder, method],
                    *missing[base_corpus, base_embedder, method],
                    *(m for m in POOL_METRICS if m not in both)}
            out += [{"method": method, "corpus": corpus, "embedder": embedder,
                     "base_corpus": base_corpus, "base_embedder": base_embedder,
                     **{k: v for k, v in row.items()
                        if k not in ("corpus", "embedder", "method", "baseline")}}
                    for row in compare((corpus, embedder), method, other, rows, base, skip)]
    return out


def index_table(needs: dict[str, tuple[str, ...]], quality: Runs | None = None) -> list[dict]:
    """Median time of each build step per corpus, then one row per method that adds
    up the steps it needs (`needs` maps a method to those steps). The timings must
    come from the code that wrote the `quality` files of the same corpus and embedder."""
    out = []
    for path in sorted((RAW / "index").glob("*.jsonl")):
        corpus, embedder = path.stem.split("__")
        written = read_rows(path)
        code = one_code(path, written, "index build",
                        f"lrr.index_stats --corpus {corpus} --embedder {embedder}")
        same_code_as_quality(path, code, "index build", quality or {})
        made = made_by(written)
        by_step: dict[str, list[dict]] = defaultdict(list)
        for row in written:
            by_step[row["step"]].append(row)
        steps = {}
        for step, rows in by_step.items():
            times = [r["seconds"] for r in rows]
            steps[step] = median(times)
            out.append({"corpus": corpus, "embedder": embedder, "kind": "step", "name": step,
                        "repeats": len(rows), "seconds": round(median(times), 4),
                        "seconds_min": round(min(times), 4), "seconds_max": round(max(times), 4),
                        "items": rows[-1]["items"], "bytes": rows[-1]["bytes"],
                        "load1_max": max(r["load1"] for r in rows), **made})
        for method, wanted in needs.items():
            if all(step in steps for step in wanted):
                out.append({"corpus": corpus, "embedder": embedder, "kind": "method",
                            "name": method, "repeats": "", "seconds": round(
                                sum(steps[step] for step in wanted), 4),
                            "seconds_min": "", "seconds_max": "", "items": "", "bytes": "",
                            "load1_max": "", **made})
    return out


def dirty_note(tables: dict[str, list[dict]]) -> str:
    """Development runs are allowed, but a table from them must not pass unnoticed."""
    dirty = [name for name, rows in tables.items() if any("+dirty" in r["code"] for r in rows)]
    if not dirty:
        return ""
    return (f"note: {', '.join(dirty)} come from a tree with uncommitted changes (their code "
            "ends in +dirty); rerun from a clean commit before reporting them")


def write_tables(tables: dict[str, list[dict]]) -> None:
    """Write each table; an empty one removes its old CSV, so a table from an earlier
    run cannot pass for one from this run (a stage may have been skipped)."""
    empty, removed = [], []
    for name, rows in tables.items():
        if rows:
            print(write_csv(OUT / name, rows))
            continue
        empty.append(name)
        if (OUT / name).exists():
            (OUT / name).unlink()
            removed.append(name)
    if empty:
        print(f"no rows for {', '.join(empty)}"
              + (f"; removed the old {', '.join(removed)}" if removed else ""))


def write_all() -> None:
    from lrr.index_stats import NEEDS
    from lrr.summary_contrasts import contrast_pairs

    runs = load_retrieval()
    note = stale_note(runs)
    if note:
        print(note)
    tables = {"retrieval.csv": retrieval_table(runs),
              "retrieval_vs_dense.csv": retrieval_pairs(runs),
              "retrieval_pairs.csv": method_pairs(runs),
              "retrieval_conditions.csv": condition_pairs(runs, CONDITIONS),
              "retrieval_contrasts.csv": contrast_pairs(runs),
              "retrieval_latency.csv": latency_table(runs),
              "index_build.csv": index_table(NEEDS, runs)}
    write_tables(tables)
    dirty = dirty_note(tables)
    if dirty:
        print(dirty)


def main() -> None:
    """Problems with the raw files are reported as one line, not a traceback."""
    try:
        write_all()
    except ValueError as error:
        raise SystemExit(f"lrr.summary: {error}") from None


if __name__ == "__main__":
    main()

"""Summary tables of embed_gap from its raw rows, rebuilt without re-running anything.

    python -m lrr.next.embed_gap.summary

Retrieval: every cell against today's setting re-run at this code (QI-P0) on the same
questions, per size, method and group; the graph_expand lead over hybrid_rerank as a
difference in differences; the reproduction of the published rows. The diagnostic
shifted-query cells go in a table of their own, without a method name. Probe and
geometry tables come from summary_probe.py and summary_geometry.py. Holm's adjustment
is applied over each pre-named family, which spans the retrieval and probe tables.

The summary refuses to run without the checks rows or after an enforced check failed,
and every raw file it reads (checks and costs included) must come from one code
version, so no table can stand on a failed precondition or on code another table did
not run.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from lrr import stats
from lrr.corpus import ROOT
from lrr.next import common
from lrr.next.embed_gap import cost, summary_geometry, summary_probe
from lrr.next.embed_gap.inference import verdict
from lrr.next.embed_gap.retrieve import reproduce
from lrr.next.embed_gap.settings import BASELINE, CELL, SEARCH_TEXT, SLUG
from lrr.store import read_rows
from lrr.summary import kinds_of

METRICS = ("recall@5", "ndcg@10", "mrr", "shown_recall@5")
PRIMARY_CELLS = ("Q0-P0", "QI-PH")  # the two retrieval members of the primary family
FAMILY_SIZES = {"primary": 4, "mechanism": 3}
MULTI = "multi-chunk"  # questions with evidence on a note of more than one chunk
PUBLISHED_PROBE = ROOT / "results" / "raw" / "bench" / "ann_probe__XL.jsonl"


def size_of(corpus: str) -> str:
    return corpus.removeprefix("vault-")


def groups_of(row: dict, multi: frozenset[tuple[str, str]]) -> list[str]:
    extra = [MULTI] if (row["corpus"], row["id"]) in multi else []
    return ["all", *kinds_of(row), *extra]


def run_of(row: dict) -> str:
    """The method of a row, or for a diagnostic row (no method) what search it was."""
    return row["method"] if row.get("method") is not None else row["search"]


def by_run(rows: Sequence[dict]) -> dict[tuple[str, str, str], list[dict]]:
    """Rows per corpus, cell and method (or search), sorted by question id."""
    runs: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        runs[(row["corpus"], row["cell"], run_of(row))].append(row)
    return {key: sorted(found, key=lambda r: r["id"]) for key, found in runs.items()}


def _grouped(rows: Sequence[dict], multi: frozenset[tuple[str, str]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for group in groups_of(row, multi):
            out[group].append(row)
    return out


def retrieval_table(rows: Sequence[dict], multi: frozenset[tuple[str, str]] = frozenset()
                    ) -> list[dict]:
    """Means with Wilson intervals per size, cell, method and group."""
    out = []
    for (corpus, name, method), found in sorted(by_run(rows).items()):
        cell = CELL[name]
        for group, chosen in _grouped(found, multi).items():
            interval = stats.interval([r["recall@5"] for r in chosen], bounded=True)
            pooled = [r["pool_recall"] for r in chosen if "pool_recall" in r]
            out.append({"size": size_of(corpus), "cell": name, "query_variant": cell.query,
                        "passage_variant": cell.passage, "arm": cell.arm, "method": method,
                        "changes_model": cell.changes_model, "group": group, "n": len(chosen),
                        "recall@5": interval.mean, "recall@5_low": interval.low,
                        "recall@5_high": interval.high,
                        **{m: sum(r[m] for r in chosen) / len(chosen) for m in METRICS[1:]},
                        "pool_recall": sum(pooled) / len(pooled) if pooled else None,
                        "context_tokens": sum(r["context_tokens"] for r in chosen) / len(chosen)})
    return out


def _family(corpus: str, name: str, method: str, metric: str, group: str) -> str:
    primary = (corpus == "vault-XL" and name in PRIMARY_CELLS and method == "dense"
               and metric == "recall@5" and group == "all")
    return "primary" if primary else "exploratory"


def retrieval_pairs(rows: Sequence[dict], multi: frozenset[tuple[str, str]] = frozenset()
                    ) -> list[dict]:
    """Every cell against QI-P0 of the same run, per metric and group."""
    runs = by_run(rows)
    out = []
    for (corpus, name, method), found in sorted(runs.items()):
        base = runs.get((corpus, BASELINE, method))
        if name == BASELINE or base is None:
            continue
        if [r["id"] for r in found] != [r["id"] for r in base]:
            raise ValueError(f"{corpus} {name} {method}: not the questions of {BASELINE}")
        grouped, base_grouped = _grouped(found, multi), _grouped(base, multi)
        for group, chosen in grouped.items():
            for metric in METRICS:
                pair = common.paired_row([r[metric] for r in chosen],
                                         [r[metric] for r in base_grouped[group]])
                out.append({"size": size_of(corpus), "method": method, "cell": name,
                            "baseline": BASELINE, "changes_model": CELL[name].changes_model,
                            "group": group, "metric": metric, **pair,
                            "family": _family(corpus, name, method, metric, group),
                            **verdict(pair["low"], pair["high"])})
    return out


def lead_pairs(rows: Sequence[dict], multi: frozenset[tuple[str, str]] = frozenset()) -> list[dict]:
    """graph_expand minus hybrid_rerank on recall@5 per question in each cell, and that
    lead against the lead of QI-P0 (a difference in differences, exploratory)."""
    runs = by_run(rows)
    dense = {(r["size"], r["cell"]): r["direction"] for r in retrieval_pairs(rows, multi)
             if r["method"] == "dense" and r["metric"] == "recall@5" and r["group"] == "all"}
    out = []
    for corpus, name in sorted({(c, n) for c, n, _ in runs}):
        expand, rerank = runs.get((corpus, name, "graph_expand")), runs.get(
            (corpus, name, "hybrid_rerank"))
        base_expand, base_rerank = runs.get((corpus, BASELINE, "graph_expand")), runs.get(
            (corpus, BASELINE, "hybrid_rerank"))
        if not (expand and rerank and base_expand and base_rerank):
            continue
        for group, chosen in _grouped(expand, multi).items():
            ids = {r["id"] for r in chosen}
            mine = _lead(expand, rerank, ids)
            did = common.paired_row(mine, _lead(base_expand, base_rerank, ids))
            spread = stats.paired_diff(_scores(expand, ids), _scores(rerank, ids))
            out.append({"size": size_of(corpus), "cell": name,
                        "changes_model": CELL[name].changes_model, "group": group, "n": len(mine),
                        "lead": spread["diff"], "lead_low": spread["low"],
                        "lead_high": spread["high"], "did": did["diff"], "did_low": did["low"],
                        "did_high": did["high"], "p": did["p"], "differing": did["differing"],
                        "dense_direction": dense.get((size_of(corpus), name))})
    return out


def _scores(rows: Sequence[dict], ids: set[str]) -> list[float]:
    return [r["recall@5"] for r in rows if r["id"] in ids]


def _lead(expand: Sequence[dict], rerank: Sequence[dict], ids: set[str]) -> list[float]:
    """graph_expand minus hybrid_rerank per question, for the questions in `ids`."""
    return [a - b for a, b in zip(_scores(expand, ids), _scores(rerank, ids), strict=True)]


def adjust_families(rows: Sequence[dict], sizes: dict[str, int] | None = None) -> list[dict]:
    """New rows with Holm-adjusted p over each named family. With `sizes`, a family
    with fewer members than stated gets no adjusted p, since Holm over part of a
    family would understate it. A pre-named member that is not testable (too few
    matched pairs) enters the adjustment with p = 1, which never lowers another
    member's adjusted p, and gets no adjusted p of its own."""
    members: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get("family") not in FAMILY_SIZES:
            continue
        if row.get("p") is not None:
            members[row["family"]].append((i, row["p"]))
        elif row.get("testable") is False:
            members[row["family"]].append((i, 1.0))
    adjusted: dict[int, float] = {}
    for family, found in members.items():
        if sizes is not None and len(found) != sizes[family]:
            print(f"family {family}: {len(found)} of {sizes[family]} members, not adjusted")
            continue
        holm = common.holm([p for _, p in found])
        adjusted |= {i: value for (i, _), value in zip(found, holm, strict=True)
                     if rows[i].get("p") is not None}
    return [{**row, "p_holm": adjusted.get(i)} for i, row in enumerate(rows)]


def unnamed(rows: list[dict]) -> list[dict]:
    """Diagnostic rows without a method name: the shifted questions use the test
    questions' own vectors, so they are never reported as a way to retrieve."""
    return [{k: v for k, v in r.items() if k != "method"} | {"search": SEARCH_TEXT}
            for r in rows]


def diagnostic_table(shifted: Sequence[dict],
                     multi: frozenset[tuple[str, str]] = frozenset()) -> list[dict]:
    return unnamed(retrieval_table(shifted, multi))


def diagnostic_pairs(shifted: Sequence[dict], plain: Sequence[dict],
                     multi: frozenset[tuple[str, str]] = frozenset()) -> list[dict]:
    """The shifted questions against today's dense run on the same questions. Today's
    rows are keyed under the search label in memory only, so the pairing finds them."""
    today = [{**r, "method": None, "search": SEARCH_TEXT} for r in plain
             if r["cell"] == BASELINE and r["method"] == "dense"]
    return [row | {"baseline_method": "dense"}
            for row in unnamed(retrieval_pairs([*shifted, *today], multi))]


def require_checks(checks: Sequence[dict]) -> None:
    """The checks step ran and no enforced check failed (None is 'not checked')."""
    if not checks:
        raise ValueError("no checks rows: run the checks step before the summary")
    failed = [r for r in checks if r["passed"] is False and r.get("enforced", True)]
    if failed:
        raise ValueError("failed checks: " + "; ".join(
            f"{r['check']} {r['corpus']} {r['variant']}" for r in failed))


def _stamp(rows: list[dict], made: dict) -> list[dict]:
    return [{**row, **made} for row in rows]


def _load(prefix: str) -> list[dict]:
    return [row for name in common.raw_names(SLUG, prefix)
            for row in common.read_rows(SLUG, name)]


def build_tables(retrieval: list[dict], multi_rows: list[dict], probe: list[dict],
                 geometry: list[dict], costs: list[dict], checks: list[dict],
                 published_probe: list[dict]) -> dict[str, list[dict]]:
    """Every table from the raw rows, each stamped with the one code version behind
    all of them."""
    require_checks(checks)
    made = common.same_code(retrieval, multi_rows, probe, geometry, costs, checks)
    multi = frozenset((r["corpus"], r["id"]) for r in multi_rows)
    tables: dict[str, list[dict]] = {}
    plain = [r for r in retrieval if not CELL[r["cell"]].diagnostic]
    shifted = [r for r in retrieval if CELL[r["cell"]].diagnostic]
    pairs_r = retrieval_pairs(plain, multi)
    twins, rc = summary_geometry.twin_flags(geometry), summary_geometry.rc_lists(geometry)
    pairs_p = summary_probe.probe_pairs(probe, rc)
    families = adjust_families([*pairs_r, *pairs_p], FAMILY_SIZES)
    if retrieval:
        tables["retrieval"] = retrieval_table(plain, multi)
        tables["retrieval_pairs"] = families[:len(pairs_r)]
        tables["lead_pairs"] = lead_pairs(plain, multi)
        tables["diagnostic_retrieval"] = diagnostic_table(shifted, multi)
        tables["diagnostic_pairs"] = diagnostic_pairs(shifted, plain, multi)
        base = by_run([r for r in plain if r["cell"] == BASELINE])
        tables["reproduce"] = [reproduce(size_of(c), m, found)
                               for (c, _, m), found in sorted(base.items())]
    if probe:
        tables["probe"] = summary_probe.probe_table(probe, twins)
        tables["probe_pairs"] = families[len(pairs_r):]
        tables["reproduce_probe"] = summary_geometry.probe_reproduce(probe, published_probe)
        tables["templates"] = summary_geometry.templates_table(probe, geometry)
        tables["geometry_links"] = summary_geometry.geometry_links(probe, geometry)
    if geometry:
        tables["geometry"] = summary_geometry.geometry_table(geometry)
    if costs:
        tables["cost"] = cost.cost_table(costs)
    return {name: _stamp(rows, made) for name, rows in tables.items()}


def main() -> None:
    tables = build_tables(_load("retrieval__"), _load("multichunk__"), _load("probe__"),
                          _load("geometry__"), _load("cost__"), _load("checks"),
                          read_rows(PUBLISHED_PROBE))
    common.remove_tables(SLUG)  # only once every table has been computed
    for table, found in tables.items():
        path = common.write_table(SLUG, table, found)
        print(f"{table}: {len(found)} rows -> {path}")


if __name__ == "__main__":
    main()

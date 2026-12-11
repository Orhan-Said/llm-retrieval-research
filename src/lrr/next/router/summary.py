"""Write the router follow-up's summary tables from its raw rows.

    python -m lrr.next.router.summary

Reads results/raw/next/router/ and writes results/summary/next_router__<table>.csv,
removing this follow-up's old tables first, so it can be run again at any time
without re-running the experiment. Each table holds the rows of one code version,
and each stage's raw files must share one (`one_code_per_stage`), because the report
reads across tables.
The composed tables (H3) appear only once the compose stage has written rows; a
composed self-check that failed stops the summary after its own table.
"""

from __future__ import annotations

import sys
from statistics import median

from lrr.corpus import load_questions
from lrr.next.common import raw_names, read_rows, remove_tables, same_code, write_table
from lrr.next.router import composed_tables as ct
from lrr.next.router.ceiling import ceiling_pairs, ceiling_table
from lrr.next.router.compose import CORPUS
from lrr.next.router.routing import router_pairs, routing_table
from lrr.retrieval.latency import round_stats
from lrr.stats import interval

SLUG = "router"
# The raw files each stage writes from one `run_base`. The report reads across them
# (H1 from routing and training, the ceiling from ceiling_pairs, gold and reproduce),
# so a re-run that stopped halfway must not leave two versions side by side. The
# llm-free stage also writes retrieval__<corpus>__<method> files.
LLM_FREE = ("training", "model", "gold", "routes", "reproduce", "ceiling")
COMPOSE = ("composed", "composed_check", "llm_router")


def sweep_table(lines: list[dict]) -> list[dict]:
    """Every classifier and keyword setting on every corpus and target."""
    out = []
    for r in lines:
        if r["router"] not in ("classifier", "keyword"):
            continue
        parts = dict(p.split("=") for p in r["setting"].split(";")) if "=" in r["setting"] \
            else {}
        out.append({"router": r["router"], "setting": r["setting"],
                    "lambda": parts.get("lambda"), "threshold": parts.get("threshold"),
                    "seeds": parts.get("seeds"), "corpus": r["corpus"], "target": r["target"],
                    "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
                    "fp_rate": r["fp_rate"], "primary": r["primary"],
                    "seen_on_test": r["seen_on_test"], "code": r["code"],
                    "commit": r["commit"]})
    return out


def training_table(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        for cv in r["cv"]:
            out.append({"seeds": len(r["seeds"]), "kept": r["kept"],
                        "dropped_test": r["dropped_test"], "dropped_dup": r["dropped_dup"],
                        "positives": r["positives"],
                        "ghost_template_false_kept": r["ghost_template_false_kept"],
                        "lambda": cv["lambda"], "cv_f1": round(cv["f1_mean"], 6),
                        "cv_f1_per_fold": " ".join(f"{v:.4f}" for v in cv["f1_per_fold"]),
                        "chosen": cv["lambda"] == r["lambda_chosen"], **same_code([r])})
    return out


def gold_table(rows: list[dict]) -> list[dict]:
    out = []
    for size in dict.fromkeys(r["size"] for r in rows):
        mine = [r for r in rows if r["size"] == size]
        for target, part in (("gold_reachable", mine),
                             ("sql_friendly", [r for r in mine if r["sql_friendly"]])):
            cell = interval([r["em"] for r in part])
            out.append({"size": size, "target": target, "n": len(part),
                        "exact": round(cell.mean, 6), "exact_low": round(cell.low, 6),
                        "exact_high": round(cell.high, 6),
                        "median_ms": round(median(r["seconds"] for r in part) * 1000, 4),
                        "build_s": mine[0]["build_s"], **same_code(part)})
    return out


def reproduce_table(rows: list[dict]) -> list[dict]:
    keep = ("corpus", "method", "compared", "equal", "differing", "fields_differing",
            "max_abs_diff", "only_published", "only_rerun", "reproduces", "limit",
            "published_code", "published_commit")
    return [{**{k: r.get(k) for k in keep},
             "fields_differing": " ".join(r["fields_differing"]),
             "code": r["code"], "commit": r["commit"]} for r in rows]


def latency_table(rows: list[dict]) -> list[dict]:
    """Per variant the round statistics, the embedding's share of the classifier's
    time, the query plans, wrong results, and the database build times."""
    timed = [r for r in rows if "latencies_ms" in r]
    stats = {s["method"]: s for s in round_stats(timed)}
    built = {r["corpus"]: r["build_s"] for r in rows if "build_s" in r}
    full, dot = stats.get("classifier_full"), stats.get("classifier_dot")
    share = (round(1 - dot["p50_ms"] / full["p50_ms"], 4)
             if full and dot and full["p50_ms"] else None)
    out = []
    for name, s in stats.items():
        mine = [r for r in timed if r["method"] == name]
        seconds = built.get(s["corpus"], []) if name.startswith("gold_sql_") else []
        out.append({"variant": name, "corpus": s["corpus"], "rounds": s["rounds"],
                    "queries_per_round": s["queries_per_round"], "p50_ms": s["p50_ms"],
                    "p50_ms_min": s["p50_ms_min"], "p50_ms_max": s["p50_ms_max"],
                    "p95_ms": s["p95_ms"],
                    "embed_share": share if name.startswith("classifier") else None,
                    "plan": " | ".join(f"{k}: {v}" for k, v in
                                       (mine[0].get("plan") or {}).items()),
                    "vault_notes": mine[0].get("vault_notes"), "errors": s["errors"],
                    "wrong": _wrong([r["wrong"] for r in mine]),
                    "build_ms_median": round(median(seconds) * 1000, 1) if seconds else None,
                    "build_ms_min": round(min(seconds) * 1000, 1) if seconds else None,
                    "build_ms_max": round(max(seconds) * 1000, 1) if seconds else None,
                    "load1_min": s["load1_min"], "load1_max": s["load1_max"],
                    "device": mine[0].get("device"), **same_code(mine)})
    return out


def _wrong(counts: list[int | None]) -> int | None:
    """Wrong results over the rounds; empty for a variant that was never checked."""
    if all(c is None for c in counts):
        return None
    if any(c is None for c in counts):
        raise ValueError("a variant was checked in some rounds and not in others")
    return sum(c for c in counts if c is not None)


def composed_tables(composed: list[dict], checks: list[dict], cost: list[dict],
                    routing: list[dict]) -> dict[str, list[dict]]:
    """The H3 tables. Stops when the always_text self-check failed: then the composer
    does not reproduce the main summary and no composed number can be trusted."""
    questions = load_questions(CORPUS)
    check_lines = [{k: (" ".join(v) if isinstance(v, list) else v) for k, v in r.items()
                    if k not in ("at", "load1", "stage", "slug")} for r in checks]
    failed = [r for r in checks if "skipped" not in r
              and not (r["em_equal"] and r["usd_equal"])]
    if failed:
        write_table(SLUG, "composed_check", check_lines)
        raise SystemExit(f"composed self-check failed for {failed[0]['text_arm']}; "
                         "no composed table written")
    pairs = ct.composed_pairs(composed, questions)
    bounds = ct.oracle_bounds(composed)
    target = {r["id"]: r["gold_reachable"] for r in read_rows(SLUG, "routes")
              if r["corpus"] == "vault"}
    return {"composed_check": check_lines,
            "composed": ct.composed_table(composed, questions),
            "composed_pairs": [{**p, "oracle_bounds": bounds} for p in pairs],
            "wrong_route": ct.wrong_route_costs(composed, target),
            "llm_router": [line for row in cost for line in ct.llm_router_cost(row, routing)]}


def stage_code(stage: str, names: list[str]) -> str | None:
    """The one code version behind a stage's raw files; None when it wrote none."""
    codes = {name: sorted({r["code"] for r in read_rows(SLUG, name)}) for name in names}
    found = {code for listed in codes.values() for code in listed}
    if len(found) > 1:
        listed = ", ".join(f"{name}={'|'.join(c)}" for name, c in codes.items() if c)
        raise ValueError(f"the {stage} stage's files come from more than one code version "
                         f"({listed}); run the stage again")
    return found.pop() if found else None


def one_code_per_stage() -> None:
    """Refuse raw files that mix code versions within a stage, and composed rows whose
    routes came from other code (the compose stage refuses those when it runs; this
    catches an llm-free re-run after it)."""
    free = stage_code("llm-free", [*LLM_FREE, *raw_names(SLUG, "retrieval__")])
    composed = stage_code("compose", list(COMPOSE))
    if composed is not None and composed != free:
        raise ValueError(f"the compose stage's rows come from code {composed}, the llm-free "
                         f"stage's from {free}; run the compose stage again")


def free_tables() -> dict[str, list[dict]]:
    """The tables of the LLM-free stage and the latency run."""
    routes = read_rows(SLUG, "routes")
    lines = routing_table(routes) if routes else []
    ceiling = read_rows(SLUG, "ceiling")
    return {"routing": lines,
            "router_pairs": router_pairs(routes, "classifier", "keyword", "gold_reachable")
            if routes else [],
            "sweep": sweep_table(lines),
            "training": training_table(read_rows(SLUG, "training")),
            "gold": gold_table(read_rows(SLUG, "gold")),
            "reproduce": reproduce_table(read_rows(SLUG, "reproduce")),
            "ceiling": ceiling_table(ceiling), "ceiling_pairs": ceiling_pairs(ceiling),
            "latency": latency_table(read_rows(SLUG, "latency"))}


def write(built: dict[str, list[dict]]) -> int:
    for name, rows in built.items():
        path = write_table(SLUG, name, rows)
        print(f"{name}: {len(rows)} lines" + (f" -> {path}" if path else " (none)"))
    return sum(bool(rows) for rows in built.values())


def main() -> int:
    if not raw_names(SLUG):
        print("summary: no raw rows for the router follow-up yet")
        return 0
    one_code_per_stage()
    removed = remove_tables(SLUG)
    free = free_tables()
    written = write(free)
    composed = read_rows(SLUG, "composed")
    if composed:
        written += write(composed_tables(composed, read_rows(SLUG, "composed_check"),
                                         read_rows(SLUG, "llm_router"), free["routing"]))
    else:
        print("composed: no composed rows yet (needs the paid run), no H3 table")
    print(f"summary: {written} tables written, {len(removed)} old ones removed first")
    return 0


if __name__ == "__main__":
    sys.exit(main())

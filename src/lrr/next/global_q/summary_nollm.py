"""The tables of global_q that need no model: coverage, communities, retention, costs and
reproduction.

    python -m lrr.next.global_q.summary_nollm

Reads the raw rows of both corpora (whatever exists; a corpus with no rows of a kind
adds nothing) and writes results/summary/next_global_q__coverage, __communities,
__retention, __costs and __reproduce. A table with no rows is removed, so an old table
cannot pass for a new one. It can be run again at any time. Retention reads the
summary files, which a paid stage writes; until then that table is absent, and the
costs table has no measured column.
"""

from __future__ import annotations

import statistics

from lrr.next.common import raw_names, read_rows, same_code, write_table
from lrr.next.global_q import communities, questions, summaries
from lrr.next.global_q.settings import CORPORA, LEVELS, SEED, SLUG
from lrr.next.global_q.summary import answer_rows, build_cost
from lrr.vault.build import SIZES
from lrr.vault.world import build_world

COVERAGE_FIELDS = ("recall@5", "recall@10", "complete@5", "ceiling@10", "scope@10")


def _mean(values: list) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def coverage_table(rows: list[dict]) -> list[dict]:
    """Per corpus, method and scope: mean coverage over the questions."""
    out = []
    keys = sorted({(r["corpus"], r["method"], r["scope"]) for r in rows})
    for corpus, method, scope in keys:
        mine = [r for r in rows if (r["corpus"], r["method"], r["scope"]) == (corpus, method,
                                                                                scope)]
        out.append({"corpus": corpus, "method": method, "scope": scope, "n": len(mine),
                    **{field: _mean([r.get(field) for r in mine]) for field in COVERAGE_FIELDS},
                    "spread_c1_median": statistics.median(r["spread_c1"] for r in mine)})
    return out


def communities_table(corpus: str, rows: list[dict], timing: list[dict]) -> list[dict]:
    graph, titles = communities.link_graph(communities.vault_of(corpus))
    shape = communities.structure(rows, graph, titles)
    mine = [t for t in timing if t["corpus"] == corpus]
    wall = [t["wall_s"] for t in mine]
    times = {"wall_s_median": statistics.median(wall) if wall else None,
             "wall_s_min": min(wall, default=None), "wall_s_max": max(wall, default=None),
             "cpu_over_wall": (sum(t["cpu_s"] for t in mine) / sum(wall)) if wall else None,
             "errors": sum(not t["matches_stored"] for t in mine)}
    return [{"corpus": corpus, "level": level, **shape[level], **times}
            for level in LEVELS if level in shape]


def retention_table(corpus: str, rows: list[dict]) -> list[dict]:
    """Per summary set and fact: values found word for word, and values in all."""
    lookup = summaries.fact_lookup(build_world(SEED,
                                               SIZES[questions.size_of(corpus)]))
    totals: dict[tuple, list[int]] = {}
    for row in rows:
        if row.get("error"):
            continue
        found = summaries.retained(row["summary"], summaries.member_facts(row["members"],
                                                                           lookup))
        for fact, (kept, n) in found.items():
            key = (row["level"], row["target"], row["set"], fact)
            total = totals.setdefault(key, [0, 0])
            totals[key] = [total[0] + kept, total[1] + n]
    return [{"corpus": corpus, "level": level, "target": target, "set": set_no,
             "fact": fact, "kept": kept, "n": n}
            for (level, target, set_no, fact), (kept, n) in sorted(totals.items())]


def costs_table(corpus: str, quotes: list[dict], answers: list[dict]) -> list[dict]:
    out = []
    for quote in quotes:
        if quote["kind"] != "answers":
            continue
        arm = quote["arm"]
        paid = [r["usd"] for r in answers if r["arm"] == arm and not r.get("error")]
        out.append({"corpus": corpus, "arm": arm,
                    "quote_typical_usd": quote["quote_typical_usd"],
                    "quote_bound_usd": quote["quote_bound_usd"],
                    "measured_usd_per_q": _mean(paid), "build_usd": build_cost(corpus, arm),
                    "prompt_tokens_per_q": quote["prompt_tokens_per_q"]})
    return out


def rows_of(prefix: str) -> list[dict]:
    return [row for name in raw_names(SLUG, prefix) for row in read_rows(SLUG, name)]


def write(table: str, rows: list[dict], behind: list[dict]) -> None:
    made = same_code(behind) if rows else {}
    path = write_table(SLUG, table, [row | made for row in rows])
    print(f"{table}: {len(rows)} rows -> {path or 'none written'}", flush=True)


def main() -> None:
    tables: dict[str, tuple[list[dict], list[dict]]] = {
        name: ([], []) for name in ("coverage", "communities", "retention", "costs",
                                    "reproduce")}
    coverage_rows = rows_of("coverage__")
    tables["coverage"] = (coverage_table(coverage_rows), coverage_rows)
    for corpus in CORPORA:
        stored = read_rows(SLUG, communities.name_of(corpus))
        if stored:
            made, behind = tables["communities"]
            timing = read_rows(SLUG, communities.timing_name(corpus))
            tables["communities"] = (made + communities_table(corpus, stored, timing),
                                     behind + stored + timing)
        built = rows_of(f"summaries__{corpus}__")
        if built:
            made, behind = tables["retention"]
            tables["retention"] = (made + retention_table(corpus, built), behind + built)
        quotes = read_rows(SLUG, f"costs__{corpus}")
        if quotes:
            made, behind = tables["costs"]
            answers = answer_rows(corpus)  # measured_usd_per_q and build_usd read these
            tables["costs"] = (made + costs_table(corpus, quotes, answers),
                               behind + quotes + answers + built)
        reproduced = rows_of(f"reproduce__{corpus}__")
        if reproduced:
            made, behind = tables["reproduce"]
            tables["reproduce"] = (made + [{"corpus": corpus} | row for row in reproduced],
                                   behind + reproduced)
    for table, (rows, behind) in tables.items():
        write(table, rows, behind)


if __name__ == "__main__":
    main()

"""Write the follow-up's summary tables from its raw rows; runs nothing again.

    python -m lrr.next.pg_bm25.summary

Every raw file must come from one code version (`common.same_code`) and one question
set (`same_questions`), and every table row names the code. A table with no rows
removes the old file, so a table from an earlier run cannot pass for one from this run.
Tables, under results/summary/ (or the trial folder): quality, pairs, decisions,
decomposition, interactions, agreement, lexical, hybrid_timing, checks, reproduce,
engines.
"""

from __future__ import annotations

from lrr.next import common
from lrr.next.pg_bm25 import tables_quality as tq
from lrr.next.pg_bm25 import tables_runs as tr
from lrr.next.pg_bm25.settings import SIZES, SLUG

TABLES = ("quality", "pairs", "decisions", "decomposition", "interactions", "agreement",
          "lexical", "hybrid_timing", "checks", "reproduce", "engines")
TIMED = {"lexical": "lexical", "hybrid": "hybrid_timing"}
NOT_IN_TABLES = ("chunks", "scores", "notes", "lexical_chunks")


def load(prefix: str) -> dict[str, list[dict]]:
    return {name: common.read_rows(SLUG, name) for name in common.raw_names(SLUG, prefix)}


def _rows(files: dict[str, list[dict]]) -> list[dict]:
    return [row for rows in files.values() for row in rows]


def same_questions(files: dict[str, list[dict]]) -> int:
    """The one number of questions every raw row was asked with (`questions` in the
    quality rows, `queries` in the timed rows). A pass run with --limit would otherwise
    be paired with a full pass on the ids they share, with a smaller n and no message."""
    counts = {int(found) for rows in files.values() for row in rows
              if (found := row.get("questions", row.get("queries"))) is not None}
    if len(counts) > 1:
        found = ", ".join(str(c) for c in sorted(counts))
        raise ValueError(f"rows asked over different question sets ({found} questions)")
    return counts.pop() if counts else 0


def build() -> dict[str, list[dict]]:
    """Every table's rows, after checking that all raw files share one code version and
    one question set."""
    files = load("")
    made = common.same_code(*files.values())
    same_questions(files)
    rankings = _rows({n: r for n, r in files.items() if n.startswith("rankings__")})
    pairs = tq.pair_rows(rankings)
    agreement = tq.agreement_rows(rankings)
    tables: dict[str, list[dict]] = {
        "quality": tq.quality_rows(rankings), "pairs": pairs,
        "decisions": tq.decision_rows(pairs, agreement),
        "decomposition": tq.decomposition_rows(rankings),
        "interactions": tq.interaction_rows(rankings), "agreement": agreement,
        "checks": tr.check_rows(_rows({n: r for n, r in files.items()
                                       if n.startswith("checks__")})),
        "reproduce": tr.reproduce_rows(_rows({n: r for n, r in files.items()
                                              if n.startswith("reproduce__")}), rankings),
        "engines": tr.engine_rows(_rows({n: r for n, r in files.items()
                                         if n.startswith("servers__")}))}
    for part, table in TIMED.items():
        rows: list[dict] = []
        for size in SIZES:
            name = f"{part}__{size}"
            if name in files:
                rows += tr.timing_rows(tr.raw_file(name), files[name],
                                       files.get(f"explain__{part}__{size}", []))
        tables[table] = rows
    return {name: [{**{k: v for k, v in row.items() if k not in NOT_IN_TABLES}, **made}
                   for row in rows] for name, rows in tables.items()}


def main() -> None:
    tables = build()
    for name in TABLES:
        path = common.write_table(SLUG, name, tables[name])
        print(f"{name}: {len(tables[name])} rows -> {path or 'no rows, table removed'}")


if __name__ == "__main__":
    main()

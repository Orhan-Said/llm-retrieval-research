"""Write the summary tables of the same_subject follow-up from its raw rows.

    python -m lrr.next.same_subject.summary

Reads results/raw/next/same_subject/ (or the trial folder of LRR_NEXT_RESULTS), refuses
rows of more than one code version and rows written from a tree with uncommitted
changes (unless --dev, for a trial), and writes results/summary/next_same_subject__*.csv.
It runs no retrieval, so it can be run again at any time. A variant that was not run,
or whose run stopped before its vaults row, has no row in any retrieval table; the
vaults table says which are present.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from lrr.corpus import load_questions
from lrr.next.common import raw_names, read_rows, remove_tables, same_code, write_table
from lrr.next.same_subject import tables, tables_more
from lrr.next.same_subject.build import S_ROOT
from lrr.next.same_subject.decision import decide
from lrr.next.same_subject.plan import project_titles, read_notes
from lrr.next.same_subject.settings import SLUG
from lrr.next.same_subject.subsets import codeword_ids

KINDS = ("retrieval", "vaults", "proof", "df", "reproduce", "index", "mentions")
# Tables of this follow-up that another command writes from its own raw file
# (vectors.py); a summary run leaves them in place.
KEPT = ("vectors",)


def load() -> dict[str, list[dict]]:
    """Every raw row of the follow-up by kind (the folder of its file)."""
    return {kind: [row for name in raw_names(SLUG, f"{kind}/")
                   for row in read_rows(SLUG, name)] for kind in KINDS}


def check_code(rows: dict[str, list[dict]], dev: bool) -> dict[str, str]:
    """One code version behind every row; without `dev` it must be a committed one."""
    made = same_code(*rows.values())
    if "+dirty" in made["code"] and not dev:
        raise ValueError(f"rows come from code {made['code']}, a tree with uncommitted "
                         "changes; run again from a clean commit, or pass --dev for a trial")
    return made


def finished(rows: dict[str, list[dict]]) -> tuple[list[dict], list[str]]:
    """The retrieval rows of the corpora whose step finished, and the corpora left out.
    A published corpus has finished when its reproduce rows exist, a variant when its
    vaults row does: both are written after the last method, so a step stopped partway
    leaves retrieval files that must not reach a table."""
    done = {r["corpus"] for r in rows["reproduce"]} | {r["label"] for r in rows["vaults"]}
    kept = [r for r in rows["retrieval"] if r["corpus"] in done]
    left = sorted({r["corpus"] for r in rows["retrieval"]} - done)
    return kept, left


def build_tables(rows: dict[str, list[dict]]) -> dict[str, list[dict]]:
    questions = load_questions("vault-S")
    by_id = {q["id"]: q for q in questions}
    runs = tables.runs_of(rows["retrieval"])
    mentions: dict[str, dict[str, str]] = {}
    for row in rows["mentions"]:
        mentions.setdefault(row["label"], {})[row["title"]] = row["project"]
    chunks = {r["label"]: r["chunks"] for r in rows["df"]}
    pairs = tables.pairs_lines(runs)
    contrasts = tables.contrasts_lines(runs)
    decisions = decide(contrasts, pairs)
    ids = codeword_ids(questions, project_titles(read_notes(S_ROOT)))
    steps: list[tuple[str, Callable[[], list[dict]]]] = [
        ("vaults", lambda: tables_more.vaults_lines(rows["vaults"], chunks)),
        ("df", lambda: tables_more.plain_lines(rows["df"])),
        ("proof", lambda: tables_more.plain_lines(rows["proof"])),
        ("reproduce", lambda: tables_more.plain_lines(rows["reproduce"])),
        ("index_build", lambda: tables_more.plain_lines(rows["index"])),
        ("retrieval", lambda: tables.retrieval_lines(runs, by_id, mentions)),
        ("pairs", lambda: pairs),
        ("conditions", lambda: tables.conditions_lines(runs)),
        ("contrasts", lambda: tables.with_holm(contrasts, decisions)),
        ("subsets", lambda: tables_more.subsets_lines(runs, ids)),
        ("two_note", lambda: tables_more.two_note_lines(runs, by_id, mentions)),
        ("sweep", lambda: tables_more.sweep_lines(rows["vaults"], pairs, contrasts)),
        ("decision", lambda: decisions),
    ]
    out = {}
    for name, make in steps:
        out[name] = make()
        print(f"table {name}: {len(out[name])} rows", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev", action="store_true",
                        help="accept rows from uncommitted code (a trial)")
    args = parser.parse_args(argv)
    raw = load()
    kept, left = finished(raw)
    if left:
        print(f"left out (not finished): {', '.join(left)}", flush=True)
    if not kept:
        raise SystemExit("no finished corpus; run lrr.next.same_subject.run first")
    rows = {**raw, "retrieval": kept}
    try:
        made = check_code(rows, args.dev)
        built = build_tables(rows)
    except ValueError as error:
        raise SystemExit(f"lrr.next.same_subject.summary: {error}") from None
    print(f"code {made['code']}, commit {made['commit']}", flush=True)
    present = sorted({r["label"] for r in rows["vaults"]})
    print(f"variants present: {', '.join(present) or 'none'}", flush=True)
    remove_tables(SLUG, keep=KEPT)
    for name, table in built.items():
        path = write_table(SLUG, name, table)
        if path is not None:
            print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()

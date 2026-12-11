"""Timed passes: build time, size and latency of the keyword stores and of the hybrid
stores, then EXPLAIN ANALYZE on the last build. Run alone on the machine.

    python -m lrr.next.pg_bm25.timed --size S --part lexical
    python -m lrr.next.pg_bm25.timed --size S --part hybrid --builds 1 --rounds 1 --limit 12

Writes <part>__<size> in the storage benchmark's row layout (read by
`lrr.bench.summary.summarise_file`), explain__<part>__<size> and
checks__timed-<part>__<size> (whether the code stayed the same), under
results/raw/next/pg_bm25/ or the trial folder. Like the quality pass, it holds the
follow-up's lock on both servers and refuses --limit outside a trial folder.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

from lrr.bench.data import QUESTIONS
from lrr.corpus import questions_sha
from lrr.metrics import mrr, recall_at_k
from lrr.next import common
from lrr.next.pg_bm25 import capture, catalogue, explain, inputs, timing
from lrr.next.pg_bm25.pg import connect, exclusive
from lrr.next.pg_bm25.quality import clean_servers, require_clean
from lrr.next.pg_bm25.settings import BUILDS, DEPTH, NOTES_K, ROUNDS, SIZES, SLUG, Query
from lrr.next.pg_bm25.stores_hybrid import StudyHybrid
from lrr.retrieval.provenance import versions


def judges(data: inputs.Inputs, asked: Sequence[dict]):
    """Evidence recall@5 by note (the storage benchmark's quality) and MRR over the
    first 10 notes (the task quality)."""
    evidence = [q["evidence"] for q in asked]
    docs = data.docs

    def notes(rows: list[int]) -> list[str]:
        return list(dict.fromkeys(docs[r] for r in rows))

    def judge(_variant: str, i: int, rows: list[int]) -> float | None:
        return recall_at_k(notes(rows), evidence[i], 5) if evidence[i] else None

    def task(_variant: str, i: int, rows: list[int]) -> float | None:
        return mrr(notes(rows)[:NOTES_K], evidence[i]) if evidence[i] else None

    return judge, task


def explain_rows(stores: list, queries: Sequence[Query], base: dict) -> list[dict]:
    rows = []
    for store in stores:
        for variant in store.variants:
            if isinstance(store, StudyHybrid):
                found = explain.inprocess_pass(store, variant, queries)
            elif catalogue.postgres(store):
                found = explain.explain_pass(store, variant, queries)
            else:
                continue
            rows += [{**base, **row} for row in found]
            print(f"{base['size']} explain {store.name:26} {variant:16} {len(found)} questions",
                  flush=True)
    return rows


def run(size: str, part: str, builds: int, rounds: int, limit: int | None) -> None:
    asked = inputs.questions(limit)
    stop_conn = connect("textsearch")
    data = inputs.load_inputs(size, stop_conn, asked)
    stop_conn.close()
    queries = inputs.make_queries(asked, data.stop)
    base = common.run_base(size=size, part=part, stage="timed", rows=len(data.chunks),
                           queries=len(queries), k=DEPTH, builds=builds, rounds=rounds,
                           quality_is="evidence recall@5 by note",
                           task_quality_is="MRR over the first 10 notes",
                           questions_sha=questions_sha(QUESTIONS))
    print(f"{size} {part}: {len(data.chunks)} chunks, {len(queries)} questions, "
          f"code {base['code']}", flush=True)
    judge, task = judges(data, asked)
    stores = catalogue.MAKERS[part](size)
    try:
        path = timing.run_timed(common.raw_path(SLUG, f"{part}__{size}"), base, stores, data,
                                queries, DEPTH, judge, builds, rounds, task)
        print(f"{size} {part}: wrote {path}", flush=True)
        rows = explain_rows(stores, queries, base)
        if rows:
            print(common.write_rows(SLUG, f"explain__{part}__{size}", rows), flush=True)
        # The timed pass's own checks file (part timed-<part>, apart from the quality
        # pass's checks of the same part), read into the checks table.
        constant = capture.code_check(base, versions())
        common.write_rows(SLUG, f"checks__timed-{part}__{size}",
                          [{**base, "part": f"timed-{part}", **constant}])
        print(f"{size} {part}: code_constant {constant['passed']}", flush=True)
    finally:
        clean_servers()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--part", choices=catalogue.TIMED_PARTS, required=True)
    parser.add_argument("--builds", type=int, default=BUILDS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--limit", type=int, default=None,
                        help="first N questions only, for a trial")
    args = parser.parse_args(argv)
    require_clean(os.environ, args.limit)
    with exclusive():
        run(args.size, args.part, args.builds, args.rounds, args.limit)


if __name__ == "__main__":
    main(sys.argv[1:])

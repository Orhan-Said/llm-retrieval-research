"""Quality passes: every store of a part built twice, every question ranked with every
variant, and the checks the report's sentences rest on. Nothing here is timed, so it
can run beside other work.

    python -m lrr.next.pg_bm25.quality --size S
    python -m lrr.next.pg_bm25.quality --size S --parts lexical --limit 12   # a trial

Writes, under results/raw/next/pg_bm25/ (or the trial folder): rankings__<part>__<size>,
checks__<part>__<size>, servers__<part>__<size> and reproduce__<size>. Every row carries
the code and commit of `common.run_base()`, taken once as the pass starts.

The commands of this follow-up run one at a time: each holds an advisory lock on both
servers (`pg.exclusive`) and drops every pgbm25 object when it ends, so a second command
stops at once instead of dropping the first one's tables. --limit is refused outside a
trial folder.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from lrr.bench.data import QUESTIONS
from lrr.corpus import questions_sha
from lrr.next import common
from lrr.next.pg_bm25 import capture, catalogue, explain, inputs, reproduce
from lrr.next.pg_bm25.pg import connect, drop_everything, exclusive, facts
from lrr.next.pg_bm25.settings import DEPTH, QUALITY_BUILDS, SIZES, SLUG, SQLITE_VERSION, Query
from lrr.next.pg_bm25.stores_lexical import TextsearchStore
from lrr.retrieval.provenance import git_commit, versions

PARTS = ("reproduce", *catalogue.PARTS)


def require_clean(environ: Mapping[str, str], limit: int | None = None,
                  commit: Callable[[], str] = git_commit) -> str:
    """Refuse uncommitted code, or a question limit, unless the rows go to a trial
    folder: a full run cannot spend an hour before `common.write_rows` refuses its rows,
    and a run over fewer questions cannot land beside the full runs."""
    if limit is not None and not environ.get(common.RESULTS_ENV):
        raise SystemExit(f"--limit is for trials: set {common.RESULTS_ENV} to a scratch "
                         "folder, or run every question")
    found = commit()
    if "+dirty" in found and not environ.get(common.RESULTS_ENV):
        raise SystemExit(f"code {found} has uncommitted changes: commit first, or set "
                         f"{common.RESULTS_ENV} to a scratch folder for a trial run")
    return found


def store_checks(store: Any, kept: capture.Kept, rows: list[dict],
                 queries: Sequence[Query]) -> list[dict]:
    checks = capture.same_across_builds(store.name, kept, [q.id for q in queries])
    if isinstance(store, TextsearchStore):
        checks += [capture.topk_check(store, queries, v, DEPTH) for v in store.variants]
    if catalogue.postgres(store):
        checks += [explain.plan_check(store, v, queries, catalogue.expected_indexes(store, v))
                   for v in store.variants]
    if hasattr(store, "parts"):
        checks += capture.vector_check(store.name, rows)
    return checks


def run_part(part: str, size: str, data: inputs.Inputs, queries: list[Query],
             asked: list[dict], base: dict, builds: int) -> None:
    rankings: list[dict] = []
    checks: list[dict] = []
    for store in catalogue.MAKERS[part](size):
        kept = capture.collect_builds(store, data, queries, builds, DEPTH)
        rows = capture.ranking_rows(store, kept, data, queries, asked, base, part)
        found = store_checks(store, kept, rows, queries)
        store.drop()
        rankings += rows
        checks += found
        failed = [f"{c['check']}/{c['variant']}" for c in found if not c["passed"]]
        print(f"{size} {part:9} {store.name:26} builds {builds} rows {len(rows):5} "
              f"checks {len(found)} failed {failed}", flush=True)
    checks.append(capture.code_check(base, versions()))
    common.write_rows(SLUG, f"rankings__{part}__{size}", rankings)
    common.write_rows(SLUG, f"checks__{part}__{size}",
                      [{**base, "size": size, "part": part, **c} for c in checks])
    print(f"{size} {part:9} wrote {len(rankings)} ranking rows and {len(checks)} checks",
          flush=True)


def server_rows(size: str, part: str, base: dict) -> list[dict]:
    rows = [{**base, "size": size, "part": part, "engine": "sqlite",
             "versions": {"sqlite": SQLITE_VERSION}}]
    for server in ("textsearch", "paradedb"):
        conn = connect(server)
        rows.append({**base, "size": size, "part": part, "engine": server,
                     **facts(conn, server)})
        conn.close()
    return rows


def clean_servers() -> None:
    for server in ("textsearch", "paradedb"):
        conn = connect(server)
        dropped = drop_everything(conn)
        conn.close()
        print(f"dropped {len(dropped)} pgbm25 tables on {server}", flush=True)


def run(size: str, parts: Sequence[str], limit: int | None, builds: int) -> None:
    asked = inputs.questions(limit)
    base = common.run_base(size=size, stage="quality", questions=len(asked), k=DEPTH,
                           questions_sha=questions_sha(QUESTIONS))
    print(f"{size}: {len(asked)} questions, code {base['code']}", flush=True)
    if "reproduce" in parts:
        rows = reproduce.reproduce_size(size, asked)
        common.write_rows(SLUG, f"reproduce__{size}", [{**base, **r} for r in rows])
        print(f"{size} reproduce {[(r['method'], r['reproduces']) for r in rows]}", flush=True)
    keyword_parts = [p for p in parts if p != "reproduce"]
    if not keyword_parts:
        return
    stop_conn = connect("textsearch")
    data = inputs.load_inputs(size, stop_conn, asked)
    stop_conn.close()
    queries = inputs.make_queries(asked, data.stop)
    print(f"{size}: {len(data.chunks)} chunks, {len(data.stop)} stop words", flush=True)
    try:
        for part in keyword_parts:
            common.write_rows(SLUG, f"servers__{part}__{size}", server_rows(size, part, base))
            run_part(part, size, data, queries, asked, base, builds)
    finally:
        clean_servers()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--limit", type=int, default=None,
                        help="first N questions only, for a trial")
    parser.add_argument("--builds", type=int, default=QUALITY_BUILDS)
    args = parser.parse_args(argv)
    require_clean(os.environ, args.limit)
    with exclusive():
        run(args.size, args.parts, args.limit, args.builds)


if __name__ == "__main__":
    main(sys.argv[1:])

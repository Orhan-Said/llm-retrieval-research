"""Time the routers, the gold structured path and the text path, interleaved.

    python -m lrr.next.router.latency --rounds 5

Follows `lrr.retrieval.latency`: one warm-up round that is thrown away, then kept
rounds in which every variant answers every question, in an order that rotates with
the question and the round (`method_order`), so drift and background load fall on
all variants alike. Questions are the vault questions the label marks as answerable
by a frontmatter query (every one has a gold query). Every timed call keeps its
result; after each round the gold answers and the router decisions must equal the
untimed ones (`wrong`); the text path's results are kept but not checked, so its
`wrong` is empty rather than 0. An exception stops the run: a variant that fails is not
timed. The classifier is trained again here, as the llm-free stage trains it.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from collections.abc import Callable
from statistics import median

from lrr.corpus import load_questions
from lrr.next.common import run_base, write_rows
from lrr.next.router import classifier, gold
from lrr.next.router.ceiling import EMBEDDER, load_index
from lrr.next.router.classifier import THRESHOLD, decide, embed_questions
from lrr.next.router.routing import K_FULL, keyword_route
from lrr.retrieval.latency import method_order
from lrr.retrieval.provenance import stamp
from lrr.run_retrieval import registry

SLUG = "router"
ROUNDS = 5
BUILDS = 5
SIZES = ("S", "XL")
INDEXED = "XL"  # the size whose database is also timed with indexes
# Columns a gold query filters or joins on, besides every note table's title.
FILTERED = (("project", "team"), ("incident", "component"), ("component", "owner_team"),
            ("person", "team"), ("decision", "project"), ("links", "source"),
            ("links", "target"))
Clock = Callable[[], float]
Call = Callable[[dict], object]


def index_statements(db: sqlite3.Connection) -> list[str]:
    """CREATE INDEX for every column a gold query looks up, then ANALYZE, as the
    SQLite planner documentation asks for lookups."""
    tables = {name: [c[1] for c in db.execute(f'PRAGMA table_info("{name}")')]
              for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    wanted = [(t, "title") for t in sorted(tables) if t not in gold.NOT_NOTES]
    wanted += [(t, c) for t, c in FILTERED if c in tables.get(t, [])]
    return [f'CREATE INDEX "ix_{t}_{c}" ON "{t}" ("{c}")'
            for t, c in wanted if c in tables[t]] + ["ANALYZE"]


def plan_kind(detail: str) -> str:
    if "USING INDEX" in detail or "USING COVERING INDEX" in detail:
        return "search"
    return "scan" if detail.startswith("SCAN") else "other"


def plans(db: sqlite3.Connection, kinds: dict[str, str], questions: list[dict]) -> dict[str,
                                                                                          str]:
    """The query plan of one question per gold template, as 'kind: detail' lines."""
    out: dict[str, str] = {}
    for q in questions:
        template = gold.template_of(kinds, q)
        if template is None or template in out:
            continue
        if template == "chain":
            first = q["subtype"].split("/")[0]
            sql = (f'SELECT "{first}" FROM "{kinds[q["path"][0]]}" '
                   f"WHERE title = {gold.quote(q['path'][0])}")
        else:
            sql = gold.statement(template, q)
        details = [row[3] for row in db.execute(f"EXPLAIN QUERY PLAN {sql}")]
        out[template] = "; ".join(f"{plan_kind(d)}: {d}" for d in details)
    return out


def time_round(callables: dict[str, Call], questions: list[dict], round_: int,
               clock: Clock) -> tuple[dict[str, list[float]], dict[str, list]]:
    """Every variant on every question in the rotated order: milliseconds per call,
    and what each call returned."""
    names = list(callables)
    latencies: dict[str, list[float]] = {name: [] for name in names}
    results: dict[str, list] = {name: [] for name in names}
    for i, q in enumerate(questions):
        for name in method_order(names, i, round_):
            start = clock()
            result = callables[name](q)
            latencies[name].append(round((clock() - start) * 1000, 4))
            results[name].append(result)
    return latencies, results


def check_results(results: dict[str, list],
                  reference: dict[str, list]) -> dict[str, int | None]:
    """How many timed results differ from the untimed ones; None for a variant with
    no untimed reference (graph_expand, whose ties on MPS may reorder), which was not
    checked and must not read as checked and correct."""
    return {name: sum(a != b for a, b in zip(got, reference[name], strict=True))
            if name in reference else None for name, got in results.items()}


def builds(size: str, n: int) -> list[float]:
    """Seconds of `build_db` on one vault size, n times."""
    return [gold.database(size)[2] for _ in range(n)]


def trained(seeds: int) -> dict:
    """The primary classifier, fitted again here exactly as the llm-free stage fits
    it, so the timing does not depend on rows another run wrote."""
    texts = {q["question"] for q in load_questions("vault-S") + load_questions("musique")}
    return classifier.train(classifier.TRAIN_SEEDS[:seeds], texts)


def variants(questions: list[dict], sizes: tuple[str, ...], indexed: str | None,
             model: dict) -> tuple[dict[str, Call], dict[str, list], dict[str, dict]]:
    """The timed callables, the untimed results they must give, and per SQL variant
    its plan and note count."""
    vectors = embed_questions([q["question"] for q in questions])
    by_text = {q["question"]: v for q, v in zip(questions, vectors, strict=True)}
    calls: dict[str, Call] = {
        "keyword": lambda q: keyword_route(q["question"], K_FULL),
        "classifier_dot": lambda q: bool(decide(model, by_text[q["question"]][None, :],
                                                THRESHOLD)[0]),
        "classifier_full": lambda q: bool(decide(model, embed_questions([q["question"]]),
                                                 THRESHOLD)[0]),
    }
    reference: dict[str, list] = {
        "keyword": [keyword_route(q["question"], K_FULL) for q in questions],
        "classifier_dot": [bool(x) for x in decide(model, vectors, THRESHOLD)]}
    reference["classifier_full"] = reference["classifier_dot"]
    info: dict[str, dict] = {}
    for size in sizes:
        for name, with_index in [(f"gold_sql_{size}", False)] + (
                [(f"gold_sql_{size}_indexed", True)] if size == indexed else []):
            db, kinds, _ = gold.database(size)
            for statement in index_statements(db) if with_index else []:
                db.execute(statement)
            calls[name] = _gold_call(db, kinds)
            reference[name] = [_gold_untimed(db, kinds, q) for q in questions]
            info[name] = {"plan": plans(db, kinds, questions), "vault_notes": len(kinds)}
        index = load_index(f"vault-{size}")
        retrieve = registry(index.corpus, EMBEDDER)["graph_expand"]()
        retrieve(index, questions[0]["question"])  # warm the reranker, untimed

        def text(q: dict, index=index, retrieve=retrieve) -> list[str]:
            return retrieve(index, q["question"]).docs

        calls[f"graph_expand_{size}"] = text
    return calls, reference, info


def _gold_call(db: sqlite3.Connection, kinds: dict[str, str]) -> Call:
    def call(q: dict) -> str:
        template = gold.template_of(kinds, q)
        if template is None:
            raise ValueError(f"{q['id']}: no gold template")
        return gold.gold_answer(db, kinds, q, template)[1]
    return call


def _gold_untimed(db: sqlite3.Connection, kinds: dict[str, str], q: dict) -> str:
    found = gold.gold_for(db, kinds, q)
    if found is None or found.em != 1.0:
        raise RuntimeError(f"{q['id']}: the gold query does not reproduce the reference")
    return found.answer


def corpus_of(name: str) -> str:
    size = name.split("_")[2] if name.startswith(("gold_sql_", "graph_expand_")) else ""
    return f"vault-{size}" if size else "vault"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--limit", type=int, default=0, help="first n questions only")
    parser.add_argument("--sizes", nargs="+", default=list(SIZES))
    parser.add_argument("--indexed", default=INDEXED)
    parser.add_argument("--builds", type=int, default=BUILDS)
    parser.add_argument("--train-seeds", type=int, default=len(classifier.TRAIN_SEEDS))
    args = parser.parse_args(argv)
    from lrr.embed import device  # imported here: loading torch is slow

    base = run_base(stage="latency", embedder=EMBEDDER, device=device())
    model = trained(args.train_seeds)
    questions = [q for q in load_questions("vault-S") if q["sql_friendly"]]
    questions = questions[:args.limit] if args.limit else questions
    calls, reference, info = variants(questions, tuple(args.sizes), args.indexed, model)
    print(f"latency: {len(questions)} questions x {len(calls)} variants x {args.rounds} "
          "rounds (+1 warm-up)", flush=True)
    rows = []
    ids = [q["id"] for q in questions]
    for round_ in range(args.rounds + 1):
        started = stamp()
        latencies, results = time_round(calls, questions, round_, time.perf_counter)
        wrong = check_results(results, reference)
        print(f"round {round_}{' (warm-up, not kept)' if not round_ else ''}: "
              f"wrong {sum(v for v in wrong.values() if v is not None)}", flush=True)
        if round_:
            rows += [{**base, "corpus": corpus_of(name), "method": name, "round": round_,
                      "ids": ids, "latencies_ms": latencies[name], "errors": 0,
                      "failures": {}, "wrong": wrong[name], **info.get(name, {}),
                      "at": started["at"], "load1": started["load1"]} for name in calls]
    for size in args.sizes:
        seconds = builds(size, args.builds)
        rows.append({**base, "corpus": f"vault-{size}", "method": f"build_db_{size}",
                     "build_s": seconds})
        print(f"build_db {size}: {args.builds} builds, median {median(seconds):.2f} s",
              flush=True)
    print(write_rows(SLUG, "latency", rows))
    return 1 if any(r.get("wrong") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())

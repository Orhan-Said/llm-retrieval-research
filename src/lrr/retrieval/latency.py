"""Query latency of the retrieval methods, measured so that methods can be compared.

    python -m lrr.retrieval.latency --corpus vault-S --embedder bge-base --rounds 5 --per-type 15

The quality pass (`lrr.run_retrieval`) times each method in its own sequential
pass, possibly hours apart, so its seconds reflect whatever load there was. Here
every method answers the same seeded sample of questions in every round, the
method order rotates with each question and round, and one extra round runs
first and is thrown away. Drift and background load then fall on all methods
alike. The names follow the storage benchmark (`lrr.bench.harness`,
`lrr.bench.summary`): rounds, rotation, `p50_ms` as the median round with the
fastest and slowest round beside it.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from lrr.bench.harness import rotate
from lrr.corpus import ROOT, check_corpus, load_questions, questions_sha
from lrr.retrieval.provenance import stamp, versions
from lrr.stats import percentile

OUT = ROOT / "results" / "raw" / "retrieval_latency"
SEED = 20261209
Clock = Callable[[], float]
Retrieve = Callable[..., Any]


def stratum(question: dict, corpus: str) -> str:
    """Vault questions are stratified by type. Every MuSiQue question has the same
    type, so there the hop count is the stratum, as in the summary tables."""
    return question["subtype"] if corpus == "musique" else question["type"]


def sample(questions: list[dict], per_type: int, seed: int,
           key: Callable[[dict], str] = lambda q: q["type"]) -> list[dict]:
    """Up to `per_type` answerable questions from each stratum, drawn with a fixed
    seed and returned in id order. Unanswerable questions are left out because
    the quality rows, which these timings sit beside, leave them out too."""
    groups: dict[str, list[dict]] = {}
    for q in sorted(questions, key=lambda q: q["id"]):
        if q["evidence"]:
            groups.setdefault(key(q), []).append(q)
    rng = random.Random(seed)
    picked = [q for name in sorted(groups)
              for q in rng.sample(groups[name], min(per_type, len(groups[name])))]
    return sorted(picked, key=lambda q: q["id"])


def method_order(names: list[str], question: int, round_: int) -> list[str]:
    """Every method goes first equally often, and a question's order changes from
    round to round, so warm caches and load spikes do not favour one method."""
    return rotate(names, question + round_)


def measure_round(index: Any, retrievers: dict[str, Retrieve], questions: Sequence[dict],
                  round_: int, clock: Clock) -> dict[str, dict]:
    """Every method on every question. Latencies stay aligned with `questions`; a
    failed query leaves None in its place and is counted under errors."""
    names = list(retrievers)
    latencies: dict[str, list[float | None]] = {name: [] for name in names}
    failures: dict[str, dict[str, int]] = {name: {} for name in names}
    for i, q in enumerate(questions):
        for name in method_order(names, i, round_):
            start = clock()
            try:
                retrievers[name](index, q["question"])
            except Exception as error:  # noqa: BLE001 - any failure is counted, not fatal
                latencies[name].append(None)
                kind = type(error).__name__
                failures[name] = {**failures[name], kind: failures[name].get(kind, 0) + 1}
                continue
            latencies[name].append(round((clock() - start) * 1000, 4))
    return {name: {"latencies_ms": latencies[name],
                   "errors": sum(failures[name].values()), "failures": failures[name]}
            for name in names}


def measure(path: Path, index: Any, retrievers: dict[str, Retrieve],
            questions: Sequence[dict], rounds: int, base: dict, clock: Clock = time.perf_counter,
            stamp: Callable[[], Mapping[str, Any]] = stamp) -> list[dict]:
    """Round 0 warms every method up and is not kept; rounds 1..`rounds` are written,
    one row per method and round, with the time and load as the round started."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = [q["id"] for q in questions]
    rows: list[dict] = []
    with path.open("w", encoding="utf-8") as out:
        for round_ in range(rounds + 1):
            started = stamp()
            results = measure_round(index, retrievers, questions, round_, clock)
            print(f"round {round_} done{' (warm-up, not kept)' if not round_ else ''}",
                  flush=True)
            if not round_:
                continue
            for name, result in results.items():
                row = {**base, "method": name, "round": round_, "ids": ids, **result, **started}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                rows.append(row)
    return rows


def round_stats(rows: list[dict]) -> list[dict]:
    """One line per corpus, embedder and method: the median over rounds of each
    round's p50 and p95, with the fastest and slowest round's p50 beside it."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["corpus"], r["embedder"], r["method"]), []).append(r)
    out = []
    for (corpus, embedder, method), mine in groups.items():
        kept = [[v for v in r["latencies_ms"] if v is not None] for r in mine]
        p50 = [percentile(v, 0.5) for v in kept if v]
        p95 = [percentile(v, 0.95) for v in kept if v]
        loads = [r["load1"] for r in mine]
        out.append({"corpus": corpus, "embedder": embedder, "method": method,
                    "rounds": len(mine), "queries_per_round": len(mine[0]["latencies_ms"]),
                    "p50_ms": round(median(p50), 3) if p50 else None,
                    "p50_ms_min": round(min(p50), 3) if p50 else None,
                    "p50_ms_max": round(max(p50), 3) if p50 else None,
                    "p95_ms": round(median(p95), 3) if p95 else None,
                    "errors": sum(r["errors"] for r in mine),
                    "load1_min": min(loads), "load1_max": max(loads)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--embedder", default="bge-base")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--per-type", type=int, default=15)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--methods", nargs="*")
    args = parser.parse_args()
    corpus = check_corpus(args.corpus)

    # Imported here so that the summary can use round_stats without loading models.
    from lrr.retrieval.index import build_index
    from lrr.run_retrieval import CHUNK, registry

    available = registry(corpus, args.embedder)
    names = args.methods or list(available)
    for name in names:
        if name not in available:
            raise ValueError(f"unknown method {name!r}; known methods: {', '.join(available)}")
    questions = sample(load_questions(corpus), args.per_type, args.seed,
                       key=lambda q: stratum(q, corpus))
    index = build_index(corpus, *CHUNK, args.embedder)
    retrievers = {name: available[name]() for name in names}  # builds child indexes, untimed
    base = {"corpus": corpus, "embedder": args.embedder, "seed": args.seed,
            "per_type": args.per_type, "chunk": list(CHUNK),
            "questions_sha": questions_sha(corpus), **versions()}
    path = OUT / f"{corpus}__{args.embedder}.jsonl"
    print(f"{corpus}: {len(questions)} questions x {len(names)} methods x {args.rounds} rounds")
    rows = measure(path, index, retrievers, questions, args.rounds, base)
    print(path)
    for line in round_stats(rows):
        print(f"{line['method']:24s} p50={line['p50_ms']} ms "
              f"[{line['p50_ms_min']}, {line['p50_ms_max']}] p95={line['p95_ms']} ms "
              f"errors={line['errors']} load1={line['load1_min']}-{line['load1_max']}")


if __name__ == "__main__":
    main()

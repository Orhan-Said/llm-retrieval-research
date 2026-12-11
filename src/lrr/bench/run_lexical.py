"""Keyword stores at one vault size: build time, size, latency, and how often the
evidence notes are among the first five notes returned.

    python -m lrr.bench.run_lexical --size L
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lrr.bench import harness
from lrr.bench.data import QUESTIONS, BenchData, load
from lrr.bench.lexical import PostgresFts, SqliteFts
from lrr.corpus import ROOT, load_questions, questions_sha
from lrr.metrics import recall_at_k

STORE_DIR = ROOT / "data" / "index" / "bench"
OUT = ROOT / "results" / "raw" / "bench"
DEPTH = 30  # chunks fetched per query, as the bm25 retrieval method does


def base_row(size: str, data: BenchData) -> dict:
    """What every row of one size shares; recall is scored on the question file that
    `questions_sha` names."""
    return {"size": size, "rows": len(data.texts), "queries": len(data.queries), "k": DEPTH,
            "quality_is": "evidence recall@5 by note", "questions_sha": questions_sha(QUESTIONS)}


def run(size: str, builds: int, rounds: int) -> Path:
    data = load(size)
    evidence = [q["evidence"] for q in load_questions(QUESTIONS)]

    def judge(_variant: str, i: int, rows: list[int]) -> float | None:
        if not evidence[i]:
            return None  # unanswerable questions are timed but have nothing to find
        notes = list(dict.fromkeys(data.docs[r] for r in rows))
        return recall_at_k(notes, evidence[i], 5)

    stores = [SqliteFts(STORE_DIR / size), PostgresFts()]
    return harness.run(OUT / f"lexical__{size}.jsonl", base_row(size, data), stores, data,
                       data.queries, DEPTH, judge, builds, rounds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["S", "L", "XL"], required=True)
    parser.add_argument("--builds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    print(run(args.size, args.builds, args.rounds))


if __name__ == "__main__":
    main()

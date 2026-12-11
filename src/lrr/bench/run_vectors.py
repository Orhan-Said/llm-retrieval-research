"""Vector stores at one vault size: build time, size on disk, recall@10 against
exact search and query latency.

    python -m lrr.bench.run_vectors --size L
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lrr.bench import harness
from lrr.bench.data import QUESTIONS, BenchData, K, load
from lrr.bench.stores_local import LanceStore, NumpyStore, SqliteVecStore
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.corpus import ROOT, load_questions, questions_sha
from lrr.metrics import recall_at_k

STORE_DIR = ROOT / "data" / "index" / "bench"
OUT = ROOT / "results" / "raw" / "bench"


def make_stores(root: Path, only: list[str] | None) -> list:
    stores = [NumpyStore(root), SqliteVecStore(root), LanceStore(root, indexed=False),
              LanceStore(root, indexed=True), QdrantStore(forced=False),
              QdrantStore(forced=True), PgvectorStore(indexed=False),
              PgvectorStore(indexed=True), PgvectorStore(indexed=True, m=32, ef_construction=200)]
    return [s for s in stores if not only or s.name in only]


def base_row(size: str, data: BenchData) -> dict:
    """What every row of one size shares; recall and evidence are scored on the
    question file that `questions_sha` names."""
    return {"size": size, "rows": len(data.vectors), "dim": int(data.vectors.shape[1]),
            "queries": len(data.queries), "k": K, "quality_is": "recall@10 against exact search",
            "task_quality_is": "evidence recall@10 by note, answerable questions",
            "questions_sha": questions_sha(QUESTIONS)}


def run(size: str, builds: int, rounds: int, only: list[str] | None) -> Path:
    data = load(size)
    evidence = [q["evidence"] for q in load_questions(QUESTIONS)]

    def notes_found(_variant: str, i: int, rows: list) -> float | None:
        """Share of the notes a question needs that are among the chunks returned."""
        if not evidence[i]:
            return None
        return recall_at_k([data.docs[r] for r in rows if 0 <= r < len(data.docs)],
                           evidence[i], K)

    return harness.run(OUT / f"vectors__{size}.jsonl", base_row(size, data),
                       make_stores(STORE_DIR / size, only), data, list(data.query_vectors), K,
                       lambda _variant, i, rows: data.recall(i, rows), builds, rounds, expect=K,
                       task=notes_found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["S", "L", "XL"], required=True)
    parser.add_argument("--builds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    print(run(args.size, args.builds, args.rounds, args.only))


if __name__ == "__main__":
    main()

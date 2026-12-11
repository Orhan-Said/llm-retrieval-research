"""Why does approximate search lose recall on this corpus? One controlled comparison.

The same index is searched with three kinds of query, 180 of each:

- the vault questions;
- held-out chunks: a seeded sample of chunk vectors left out of the build, so they
  are shaped like passages but are not nodes of the graph;
- in-index chunks: a seeded sample of rows that are in the index, scored with each
  query's own row removed from both the exact top ten and the returned list.

If held-out chunks fare like in-index chunks and both beat the questions, the loss
follows the shape of the query rather than graph membership. If held-out chunks
fare like questions, it is the membership that helped. Ground truth is an exact scan
over the indexed rows only. Each store is built `--builds` times, because an HNSW
build is not deterministic, and every row says which build it came from.

    python -m lrr.bench.probe_ann --size XL
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lrr.bench.data import QUESTIONS as QUESTION_FILE
from lrr.bench.data import BenchData, K, exact_kth, load
from lrr.bench.harness import FORMAT
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.corpus import ROOT, load_questions, questions_sha
from lrr.metrics import recall_at_k
from lrr.retrieval.provenance import versions

OUT = ROOT / "results" / "raw" / "bench"
SEED = 20261209
BUILDS = 3
QUESTIONS, HELD_OUT, IN_INDEX = "questions", "held-out chunks", "in-index chunks"


def sample_ids(n: int, count: int, seed: int, exclude: Collection[int] = ()) -> list[int]:
    """`count` row numbers below `n`, none of them in `exclude`, sorted so that the
    same sample always hashes the same."""
    skip = set(exclude)
    return sorted(random.Random(seed).sample([i for i in range(n) if i not in skip], count))


def ids_hash(ids: Collection[int]) -> str:
    """Short fingerprint of a set of row numbers, so two runs can be checked to have
    held out the same rows without storing them all."""
    text = ",".join(str(i) for i in sorted(ids))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Split:
    """The rows that are built and the two chunk samples asked against them."""

    indexed: BenchData       # the rows that are built, asked with the questions
    indexed_ids: list[int]   # row numbers in the full corpus, by position
    held_out: BenchData      # held-out chunk vectors asked against the indexed rows
    held_out_ids: list[int]
    in_index: BenchData      # indexed rows asked as queries
    in_index_ids: list[int]
    own: list[int]           # position in `indexed` of each in-index query's own row
    seed: int

    def kinds(self) -> Iterator[tuple[str, BenchData, list[int] | None]]:
        yield QUESTIONS, self.indexed, None
        yield HELD_OUT, self.held_out, None
        yield IN_INDEX, self.in_index, self.own


def _asking(indexed: BenchData, rows: list[int], source: BenchData) -> BenchData:
    """The indexed rows asked with `rows` of `source` as queries."""
    vectors = source.vectors[rows]
    return replace(indexed, queries=[source.texts[i] for i in rows], query_vectors=vectors,
                   kth=exact_kth(indexed.vectors, vectors))


def split(data: BenchData, held_out: list[int], in_index: list[int], seed: int) -> Split:
    """Leave `held_out` out of the build; ask with `held_out` and `in_index` rows."""
    if set(held_out) & set(in_index):
        raise ValueError("a row cannot be both held out and in the index")
    gone = set(held_out)
    keep = [i for i in range(len(data.vectors)) if i not in gone]
    vectors = data.vectors[keep]
    indexed = replace(data, texts=[data.texts[i] for i in keep],
                      docs=[data.docs[i] for i in keep], vectors=vectors,
                      kth=exact_kth(vectors, data.query_vectors))
    position = {row: p for p, row in enumerate(keep)}
    return Split(indexed, keep, _asking(indexed, held_out, data), list(held_out),
                 _asking(indexed, in_index, data), list(in_index),
                 [position[i] for i in in_index], seed)


def make_split(data: BenchData, count: int, seed: int) -> Split:
    """Two disjoint seeded samples of `count` chunks: one held out, one in the index."""
    held_out = sample_ids(len(data.vectors), count, seed)
    in_index = sample_ids(len(data.vectors), count, seed + 1, exclude=held_out)
    return split(data, held_out, in_index, seed)


def recall_without_own(data: BenchData, query: int, rows: list[int], own: int) -> float:
    """Recall over the exact top ten with the query's own row taken out of both lists.
    The own row is always in the exact top ten (no row can score higher against its
    own vector), so nine true neighbours remain. Scored by value like
    BenchData.recall; ties at the tenth score could let more than nine rows count,
    so the count is capped at nine."""
    others = [r for r in dict.fromkeys(rows) if r != own and 0 <= r < len(data.vectors)]
    scores = data.vectors[others] @ data.query_vectors[query]
    found = int((scores >= data.kth[query] - 1e-5).sum())
    return min(found, K - 1) / (K - 1)


def exact_rows(data: BenchData, query: int, k: int) -> list[int]:
    scores = data.vectors @ data.query_vectors[query]
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def ask_all(store: Any, variant: str, data: BenchData,
            own: list[int] | None) -> tuple[list[list[int]], list[float], int]:
    """Every query once. A query that raises found nothing and scores 0, so a store
    cannot look better by failing on hard queries; it and an answer of the wrong
    length are counted as errors."""
    store.use_variant(variant, data.query_vectors[0], K)
    found: list[list[int]] = []
    recalls: list[float] = []
    errors = 0
    for i in range(len(data.queries)):
        try:
            rows = store.search(data.query_vectors[i], K, variant)
        except Exception:  # noqa: BLE001 - any failure of any store is counted
            rows, errors = [], errors + 1
        else:
            errors += len(rows) != K
        found.append(rows)
        recalls.append(data.recall(i, rows) if own is None
                       else recall_without_own(data, i, rows, own[i]))
    return found, recalls, errors


def evidence_scores(data: BenchData, found: list[list[int]],
                    evidence: Sequence[list]) -> dict[str, float]:
    """Does the loss reach the task? Share of evidence found in the notes of the
    returned chunks, beside the same for the exact top ten over the indexed rows."""
    answerable = [i for i, e in enumerate(evidence) if e]
    if not answerable:
        return {}

    def mean(ranks: list[list[int]]) -> float:
        return round(float(np.mean([recall_at_k([data.docs[r] for r in ranks[i]],
                                                evidence[i], K) for i in answerable])), 4)

    exact = [exact_rows(data, i, K) for i in range(len(data.queries))]
    return {"evidence_recall@10": mean(found), "evidence_recall@10_exact": mean(exact)}


def _row(store: Any, variant: str, kind: str, data: BenchData, own: list[int] | None,
         evidence: Sequence[list], base: dict) -> dict:
    found, recalls, errors = ask_all(store, variant, data, own)
    row = {**base, "variant": variant, "queries": kind,
           "recall@10": round(float(np.mean(recalls)), 4),
           "queries_with_full_recall": int(sum(r == 1.0 for r in recalls)),
           "n": len(recalls), "errors": errors, "load1": round(os.getloadavg()[0], 2)}
    if kind == QUESTIONS:
        row = {**row, **evidence_scores(data, found, evidence)}
    print(json.dumps(row)[:230], flush=True)
    return row


def probe_store(store: Any, parts: Split, builds: int, evidence: Sequence[list]) -> list[dict]:
    """`builds` fresh builds of one store, each asked with every kind of query under
    every search setting. One row per build, setting and kind of query. The segment
    count is read right after the build and again after the queries, since Qdrant
    may merge segments while it is being asked. Every row names the code, the question
    file and the row format, like the benchmark's own rows."""
    base = {"size": parts.indexed.size, "store": store.name, "seed": parts.seed,
            **versions(), "format": FORMAT, "questions_sha": questions_sha(QUESTION_FILE),
            "held_out": len(parts.held_out_ids), "held_out_hash": ids_hash(parts.held_out_ids),
            "in_index_hash": ids_hash(parts.in_index_ids),
            "indexed_rows": len(parts.indexed.vectors)}
    rows: list[dict] = []
    for build in range(builds):
        store.fresh()
        store.drop()
        store.build(parts.indexed)
        segments = store.info().get("segments")
        made = [_row(store, variant, kind, data, own, evidence,
                     {**base, "build": build, "segments": segments})
                for variant in store.variants for kind, data, own in parts.kinds()]
        after = store.info()
        plans = after.get("plans", {})
        rows += [{**r, "segments_after": after.get("segments"),
                  **({"plan": plans[r["variant"]]} if r["variant"] in plans else {})}
                 for r in made]
        store.drop()
    return rows


def stores() -> Iterator[Any]:
    """Qdrant splits a collection into segments, each with its own graph, and searches
    them all; pgvector has one graph. The one-segment collection makes the two
    comparable and shows how much of Qdrant's recall the segments account for.
    Made one at a time, so only the store being probed holds a connection."""
    yield PgvectorStore(indexed=True)
    yield PgvectorStore(indexed=True, m=32, ef_construction=200)
    yield QdrantStore(forced=True)
    yield QdrantStore(forced=True, segments=1)


def probe(size: str, builds: int = BUILDS) -> list[dict]:
    data = load(size)
    evidence = [q["evidence"] for q in load_questions(QUESTION_FILE)]
    parts = make_split(data, len(data.queries), SEED)
    return [row for store in stores() for row in probe_store(store, parts, builds, evidence)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", default="XL", choices=["S", "L", "XL"])
    parser.add_argument("--builds", type=int, default=BUILDS)
    args = parser.parse_args()
    rows = probe(args.size, args.builds)
    path = OUT / f"ann_probe__{args.size}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()

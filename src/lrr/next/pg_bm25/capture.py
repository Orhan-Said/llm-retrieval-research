"""The quality pass: build a store, rank every question with every variant, score the
rankings as the published retrieval rows are scored, and check what a number rests on.

A store is built `QUALITY_BUILDS` times; every build is ranked, the rows come from the
last build, and `same_across_builds` says whether a rebuild changed any ranking.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from lrr.metrics import complete_at_k, mrr, recall_at_k
from lrr.next.pg_bm25.analysis import hyphen_number
from lrr.next.pg_bm25.inputs import Inputs
from lrr.next.pg_bm25.settings import EXPLAIN_QUESTIONS, NOTES_K, POOL, Query, Ranking

Kept = dict[int, dict[str, list[Ranking]]]
TOPK_TOLERANCE = 1e-5  # relative: float4 index scores carry about seven digits
VECTOR_TOLERANCE = 1e-5  # as lrr.bench.data.BenchData.recall scores by value
METRICS = ("recall@5", "recall@10", "complete@5", "mrr")


def score_ranking(chunks: Sequence[int], docs: Sequence[str], evidence: list[list[str]]) -> dict:
    """Notes in rank order without repeats, and the published retrieval metrics over
    them; an unanswerable question has nothing to find and gets None."""
    notes = list(dict.fromkeys(docs[i] for i in chunks))
    if not evidence:
        return {"notes": notes[:NOTES_K], **dict.fromkeys(METRICS)}
    return {"notes": notes[:NOTES_K], "recall@5": recall_at_k(notes, evidence, 5),
            "recall@10": recall_at_k(notes, evidence, 10),
            "complete@5": complete_at_k(notes, evidence, 5),
            "mrr": mrr(notes[:NOTES_K], evidence)}


def collect_builds(store: Any, inputs: Inputs | object, queries: Sequence[Query | Any],
                   builds: int, k: int) -> Kept:
    """Build the store `builds` times from nothing and rank every query with every
    variant after each build, once the store has settled."""
    kept: Kept = {}
    for build in range(builds):
        store.fresh()
        store.drop()
        store.build(inputs)
        store.settle()
        by_variant: dict[str, list[Ranking]] = {}
        for variant in store.variants:
            if queries:
                store.use_variant(variant, queries[0], k)
            by_variant[variant] = [store.rank(query, k, variant) for query in queries]
        kept[build] = by_variant
    return kept


def _check(check: str, store: str, variant: str, failed: list[str], detail: str) -> dict:
    return {"check": check, "store": store, "variant": variant, "passed": not failed,
            "failed_ids": failed, "detail": detail}


def same_across_builds(store: str, kept: Kept, ids: Sequence[str]) -> list[dict]:
    """Per variant: the questions whose ranking (ids and scores) differed between builds."""
    builds = sorted(kept)
    rows = []
    for variant in kept[builds[0]]:
        rankings = [kept[b][variant] for b in builds]
        failed = [qid for i, qid in enumerate(ids)
                  if any(r[i].hits != rankings[0][i].hits for r in rankings[1:])]
        rows.append(_check("same_across_builds", store, variant, failed, f"{len(builds)} builds"))
    return rows


def topk_check(store: Any, queries: Sequence[Query], variant: str, k: int,
               n: int = EXPLAIN_QUESTIONS) -> dict:
    """pg_textsearch's top k from its index against a full scoring pass with index scans
    off, compared by score value, on the first `n` questions: the questions whose plans
    `plan_uses_index` reads. A full pass scores every row, so its cost grows with the
    size (about 6 s a question at XL); every question would take hours there."""
    sample = queries[:n]
    failed = []
    for query in sample:
        index = store.rank(query, k, variant).hits
        full = store.full_scan(query, k, variant).hits
        same = len(index) == len(full) and all(
            abs(a - b) <= TOPK_TOLERANCE * max(1.0, abs(b))
            for (_, a), (_, b) in zip(index, full, strict=True))
        if not same:
            failed.append(query.id)
    return _check("topk_exact", store.name, variant, failed,
                  f"first {len(sample)} of {len(queries)} questions, top {k}, "
                  f"relative tolerance {TOPK_TOLERANCE}")


def code_check(base: dict, now: dict[str, str]) -> dict:
    """Whether the code that ends a pass is the code that started it (`now` is
    `versions()` as the pass ends). On a clean checkout it always is."""
    return {"check": "code_constant", "store": "", "variant": "",
            "passed": {key: base[key] for key in now} == now, "failed_ids": [],
            "detail": f"start {base['code']}, end {now['code']}"}


def vector_recall(vector_ids: Sequence[int], vectors: np.ndarray, query: Query,
                  pool: int = POOL) -> float:
    """Share of the exact top `pool` by score value that the vector part returned."""
    scores = vectors @ query.vector
    kth = np.sort(scores)[-pool] if scores.size >= pool else scores.min()
    found = [i for i in dict.fromkeys(vector_ids) if 0 <= i < scores.size]
    return float((scores[found] >= kth - VECTOR_TOLERANCE).sum()) / min(pool, scores.size)


def ranking_rows(store: Any, kept: Kept, inputs: Inputs, queries: Sequence[Query],
                 asked: Sequence[dict], base: dict, part: str) -> list[dict]:
    """One row per variant and question of the last build."""
    last = kept[max(kept)]
    by_id = {q["id"]: q for q in asked}
    docs = inputs.docs
    rows = []
    for variant, rankings in last.items():
        for query, ranking in zip(queries, rankings, strict=True):
            question = by_id[query.id]
            row = {**base, "size": inputs.size, "part": part, "store": store.name,
                   "variant": variant, "input": _input(store, variant), "id": query.id,
                   "type": question["type"], "subtype": question["subtype"],
                   "hyphen_number": hyphen_number(question["question"]),
                   "answerable": bool(question["evidence"]), "chunks": ranking.ids,
                   "scores": [s for _, s in ranking.hits], "zero_dropped": ranking.zero_dropped,
                   **score_ranking(ranking.ids, docs, question["evidence"])}
            if hasattr(store, "parts"):
                # A hybrid statement drops its zero rows inside SQL; its parts count them.
                lexical, vector, dropped = store.parts(query, variant)
                row["lexical_chunks"] = lexical
                row["zero_dropped"] = dropped
                row["vector_recall@30"] = vector_recall(vector, inputs.vectors, query)
            rows.append(row)
    return rows


def _input(store: Any, variant: str) -> str:
    """The query form a variant sends, as named in the design."""
    named = {"bm25": "terms", "ts_rank": "terms", "ts_rank_cd": "terms",
             "ts_rank_q": "question", "ts_rank_cd_q": "question", "presplit": "terms",
             "fts5tok": "fts5", "fts5tok-nostop": "fts5-nostop", "fts5-idf": "fts5",
             "lucene-idf": "fts5", "fts5-idf-nostop": "fts5-nostop"}
    if variant in named:
        return named[variant]
    kind = getattr(store, "kind", None)
    return kind(variant) if kind else variant


def vector_check(store_name: str, rows: list[dict]) -> list[dict]:
    """Every exact hybrid variant found NumPy's exact top 30 by value on every question."""
    out = []
    for variant in dict.fromkeys(r["variant"] for r in rows):
        if "-ef" in variant:
            continue
        failed = [r["id"] for r in rows if r["variant"] == variant
                  and r.get("vector_recall@30") not in (None, 1.0)]
        out.append(_check("vector_exact", store_name, variant, failed,
                          f"exact top {POOL} by score value within {VECTOR_TOLERANCE}"))
    return out

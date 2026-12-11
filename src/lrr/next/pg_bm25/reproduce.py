"""Whether the published bm25 and hybrid rows come back at this code.

The follow-up compares its stores with FTS5 and with the study's hybrid, so it re-runs
the two published methods over the published index and holds the per-question scores
against the published rows (`common.reproduce_row`). The hybrid embeds each question
on its own, as the published method does; a difference there points at the query
embedding, not at the stores.
"""

from __future__ import annotations

from collections.abc import Sequence

from lrr.next import common
from lrr.retrieval import methods
from lrr.retrieval.index import build_index
from lrr.run_retrieval import score

METHODS = ("bm25", "hybrid")
FIELDS = ("docs", "recall@5", "mrr", "ndcg@10")


def rerun(method: str, size: str, asked: Sequence[dict]) -> list[dict]:
    index = build_index(f"vault-{size}")
    retrieve = getattr(methods, method)
    rows = []
    for question in asked:
        if not question["evidence"]:
            continue
        result = retrieve(index, question["question"])
        rows.append({"id": question["id"], "docs": result.docs,
                     **score(result, question["evidence"])})
    return rows


def reproduce_size(size: str, asked: Sequence[dict]) -> list[dict]:
    corpus = f"vault-{size}"
    out = []
    for method in METHODS:
        rows = rerun(method, size, asked)
        out.append({"size": size, "method": method, "source": "methods",
                    **common.reproduce_row(common.published(corpus, method), rows, FIELDS)})
    return out

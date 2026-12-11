"""One retrieval pass and its reproduction row, without writing to the published folder.

`rows_for` copies the row of `lrr.run_retrieval.run` (warm-up included), because
`run` writes to results/raw/retrieval, which a follow-up must not touch. `reproduce`
holds a re-run of a published corpus against its published rows, question by question.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from lrr.corpus import count_tokens
from lrr.next.common import published, reproduce_row
from lrr.next.same_subject.settings import EMBEDDER, KS
from lrr.retrieval.index import Index
from lrr.retrieval.methods import Retrieved
from lrr.run_retrieval import pool, score, shown

# Per-question fields a re-run must give back exactly; `seconds` is a timing, `at` and
# `load1` describe the pass, and the version fields differ by design.
REPRODUCED = ("docs", "context_docs", "context_tokens", "mrr",
              *(f"{m}@{k}" for m in ("recall", "complete", "ndcg") for k in KS),
              "shown_recall@5", "shown_complete@5")
OPTIONAL = ("pool_recall", "seed_recall", "linked_recall", "pool_chunks", "trace")


def rows_for(index: Index, name: str, retrieve: Callable[..., Retrieved],
             questions: Sequence[dict], base: dict) -> list[dict]:
    """One pass over the answerable questions, rows as `lrr.run_retrieval.run` writes
    them, with `base` (settings, code version, time and load) in every row."""
    retrieve(index, questions[0]["question"])  # warm up models and caches, not timed
    rows = []
    for q in questions:
        if not q["evidence"]:
            continue
        result = retrieve(index, q["question"])
        rows.append({"corpus": index.corpus, "method": name, "embedder": index.embedder,
                     "id": q["id"], "type": q["type"], "subtype": q["subtype"],
                     "docs": result.docs, "seconds": result.seconds,
                     "context_tokens": sum(count_tokens(c) for c in result.contexts),
                     **score(result, q["evidence"]), **shown(name, result, q["evidence"]),
                     **pool(result, q["evidence"]),
                     **({"trace": result.trace} if result.trace else {}), **base})
    return rows


def reproduce(corpus: str, method: str, rows: list[dict]) -> dict:
    """Whether the re-run gave the published per-question rows, on the questions it ran
    (all 160 in a full run; a trial runs fewer and says so in `limited`)."""
    ran = {r["id"] for r in rows}
    old_all = published(corpus, method, EMBEDDER)
    old = [r for r in old_all if r["id"] in ran]
    fields = (*REPRODUCED, *(f for f in OPTIONAL if any(f in r for r in old_all)))
    return {"corpus": corpus, "method": method, "embedder": EMBEDDER,
            "questions": len(rows), "limited": len(old) < len(old_all),
            **reproduce_row(old, rows, fields)}

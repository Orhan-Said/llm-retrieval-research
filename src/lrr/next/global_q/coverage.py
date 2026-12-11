"""How much of a global question's evidence top-k retrieval can reach, and whether the
published retrieval numbers come back at this code. No model call; no API key.

    python -m lrr.next.global_q.coverage --corpus vault-S vault-L

For each of the nine vault methods of `lrr.run_retrieval.registry` and each global
question, the ranking is scored with `lrr.run_retrieval.score`, `shown` and `pool`,
the pure scoring functions of the main study (its `run`, which writes under
results/raw/retrieval, is not called). Three measures are added: `ceiling@k`, the most
recall@k can be when a question has more evidence groups than k; `scope@10`, the share
of the notes a reader must examine (`scope_notes`) that reach the top 10; and
`alt_recall@10` for GC05, over the division review notes that also state the status.
`spread_c1` counts the C1 communities that hold any evidence note.

Reproduction: the same methods on the published answerable vault questions, compared
with the published rows field by field at tolerance 0 through
`lrr.next.common.reproduce_row`, one file per method (`reproduce__<corpus>__<method>`),
so a later run of one method at another code version does not meet the other methods'
rows in one file. With `--limit N` only the first N questions of each set run (a trial),
and the published rows are filtered to the same ids.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from lrr.corpus import count_tokens, load_questions
from lrr.corpus import questions_sha as published_sha
from lrr.metrics import recall_at_k
from lrr.next.common import published, reproduce_row, run_base, write_rows
from lrr.next.global_q import communities, questions
from lrr.next.global_q.settings import CHUNK, CORPORA, EMBEDDER, SLUG
from lrr.retrieval.index import Index, build_index
from lrr.retrieval.methods import Retrieved
from lrr.run_retrieval import pool, registry, score, shown

REPRODUCED = ("docs", "mrr", "recall@5", "recall@10", "complete@5", "ndcg@10")
CEILINGS = (5, 10)
SCOPE_K = 10

Retrieve = Callable[[Index, str], Retrieved]


def spread(q: dict, members: list[list[str]]) -> int:
    """How many communities hold at least one evidence note of the question."""
    notes = {title for group in q["evidence"] for title in group}
    return sum(bool(notes.intersection(community)) for community in members)


def ceiling(groups: int, k: int) -> float:
    """The largest recall@k possible with `groups` disjoint evidence groups."""
    return min(k, groups) / groups


def scope_at(ranked: list[str], scope: list[str], k: int) -> float | None:
    """Scope notes in the top k over the most that could fit there."""
    if not scope:
        return None
    return len(set(ranked[:k]) & set(scope)) / min(k, len(scope))


def alt_recall(ranked: list[str], alt: list[str], k: int) -> float | None:
    if not alt:
        return None
    return recall_at_k(ranked, [[title] for title in alt], k)


def coverage_row(index: Index, name: str, retrieve: Retrieve, q: dict,
                 members: list[list[str]]) -> dict:
    result = retrieve(index, q["question"])
    evidence = q["evidence"]
    return {"corpus": index.corpus, "method": name, "embedder": index.embedder,
            "id": q["id"], "scope": q["scope"], "family": q["family"],
            "groups": len(evidence), **score(result, evidence),
            **shown(name, result, evidence), **pool(result, evidence),
            **{f"ceiling@{k}": ceiling(len(evidence), k) for k in CEILINGS},
            f"scope@{SCOPE_K}": scope_at(result.docs, q["scope_notes"], SCOPE_K),
            f"alt_recall@{SCOPE_K}": alt_recall(result.docs, q["alt_evidence"], SCOPE_K),
            "docs": result.docs,
            "context_tokens": sum(count_tokens(c) for c in result.contexts),
            "spread_c1": spread(q, members)}


def rerun_rows(index: Index, retrieve: Retrieve, qs: list[dict]) -> list[dict]:
    """The published questions again, with the fields the reproduction compares."""
    out = []
    for q in qs:
        if not q["evidence"]:
            continue
        result = retrieve(index, q["question"])
        found = score(result, q["evidence"])
        out.append({"id": q["id"], "docs": result.docs,
                    **{field: found[field] for field in REPRODUCED if field != "docs"}})
    return out


def reproduce_method(method: str, old: list[dict], new: list[dict]) -> dict:
    return {"method": method, **reproduce_row(old, new, REPRODUCED, tolerance=0.0)}


def run_corpus(corpus: str, names: list[str] | None, limit: int) -> None:
    index = build_index(corpus, *CHUNK, EMBEDDER)
    qs = questions.load(corpus)
    sha = questions.questions_sha(qs)
    qs = qs[:limit] if limit else qs
    members = communities.load(corpus, "C1")
    answerable = sorted((q for q in load_questions(corpus) if q["evidence"]),
                        key=lambda q: q["id"])
    answerable = answerable[:limit] if limit else answerable
    base = run_base(embedder=EMBEDDER, chunk=list(CHUNK), limit=limit)
    available = registry(corpus, EMBEDDER)
    for name in names or list(available):
        retrieve = available[name]()
        retrieve(index, qs[0]["question"])  # warm up models and caches, as run() does
        rows = [coverage_row(index, name, retrieve, q, members) | {"questions_sha": sha}
                | base for q in qs]
        write_rows(SLUG, f"coverage__{corpus}__{name}", rows)
        old = published(corpus, name)
        old = [row for row in old if row["id"] in {q["id"] for q in answerable}]
        row = reproduce_method(name, old, rerun_rows(index, retrieve, answerable))
        write_rows(SLUG, f"reproduce__{corpus}__{name}", [
            row | {"published_questions_sha": old[0].get("questions_sha") if old else None,
                   "current_questions_sha": published_sha(corpus)} | base])
        recall = sum(float(r["recall@10"]) for r in rows) / len(rows)
        print(f"coverage {corpus} {name}: {len(rows)} questions, recall@10 {recall:.3f}; "
              f"reproduce {row['equal']}/{row['compared']} equal", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", nargs="+", default=list(CORPORA), choices=CORPORA)
    parser.add_argument("--methods", nargs="*", help="default: all nine vault methods")
    parser.add_argument("--limit", type=int, default=0,
                        help="the first N global and N published questions only (a trial)")
    args = parser.parse_args()
    for corpus in args.corpus:
        run_corpus(corpus, args.methods, args.limit)


if __name__ == "__main__":
    main()

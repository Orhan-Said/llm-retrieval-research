"""Run the LLM-free retrieval methods and write raw results.

    python -m lrr.run_retrieval --corpus vault-S --methods bm25 dense

The `seconds` in these rows come from one sequential pass per method, so they
describe that pass only. Latencies to compare between methods come from
`lrr.retrieval.latency`, which interleaves the methods over repeated rounds.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from lrr.corpus import ROOT, count_tokens, load_questions, questions_sha
from lrr.metrics import complete_at_k, mrr, ndcg_at_k, recall_at_k
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_index
from lrr.retrieval.methods import Retrieved
from lrr.retrieval.provenance import stamp, versions

KS = (1, 3, 5, 10)
SHOWN_K = 5  # contexts handed to the generator
CHUNK = (256, 32)
CHILD = (64, 16)


def registry(corpus: str, embedder: str) -> dict[str, Callable[[], Callable[..., Retrieved]]]:
    out = {
        "bm25": lambda: methods.bm25,
        "dense": lambda: methods.dense,
        "hybrid": lambda: methods.hybrid,
        "hybrid_rerank": lambda: methods.hybrid_rerank,
        # Same reranker over 80 candidates, the most graph_expand may hand it, so that
        # the gain of following links is not confounded with a larger rerank pool. The
        # pools' real sizes are in the rows (pool_chunks).
        "hybrid_rerank_p80": lambda: methods.hybrid_rerank_p80,
        "parent_doc": lambda: methods.make_parent_doc(build_index(corpus, *CHILD, embedder)),
    }
    if corpus.startswith("vault-"):
        out |= {
            "graph_expand": lambda: methods.make_graph_expand(backlinks=True),
            "graph_expand_outlinks": lambda: methods.make_graph_expand(backlinks=False),
            "graph_ppr": lambda: methods.make_graph_ppr(),
        }
    return out


def score(result: Retrieved, evidence: list[list[str]]) -> dict[str, float]:
    row = {"mrr": mrr(result.docs, evidence)}
    for k in KS:
        row[f"recall@{k}"] = recall_at_k(result.docs, evidence, k)
        row[f"complete@{k}"] = complete_at_k(result.docs, evidence, k)
        row[f"ndcg@{k}"] = ndcg_at_k(result.docs, evidence, k)
    return row


def shown(name: str, result: Retrieved, evidence: list[list[str]]) -> dict:
    """The notes behind the contexts and how much evidence they cover. recall@5 ranks
    notes over every retrieved chunk, so a note whose chunk ranked sixth counts
    there although the generator never sees it; these fields score what it sees."""
    if len(result.context_docs) != len(result.contexts):
        raise ValueError(f"{name}: {len(result.contexts)} contexts but "
                         f"{len(result.context_docs)} context documents")
    docs = list(dict.fromkeys(result.context_docs))
    return {"context_docs": docs,
            f"shown_recall@{SHOWN_K}": recall_at_k(docs, evidence, SHOWN_K),
            f"shown_complete@{SHOWN_K}": complete_at_k(docs, evidence, SHOWN_K)}


POOL_STAGES = (("seeds", "seed_recall"), ("linked", "linked_recall"), ("pool", "pool_recall"))


def pool(result: Retrieved, evidence: list[list[str]]) -> dict:
    """For a method with a reranker: the share of evidence groups among the notes it
    offered the reranker (`pool_recall`) and the number of chunks offered. Link
    expansion also gets the share among its seed notes and among the notes within one
    link of a seed, which is where a link can or cannot be followed. Rank plays no
    part, so each is recall over the whole list. Other methods get no fields."""
    out: dict = {}
    for key, name in POOL_STAGES:
        if key in result.trace:
            notes = result.trace[key]
            out[name] = recall_at_k(notes, evidence, len(notes))
    if "pool" in result.trace:
        out["pool_chunks"] = result.trace["candidates"]
    return out


def run(index: Index, name: str, retrieve: Callable[..., Retrieved], questions: list[dict],
        tag: str, provenance: dict | None = None) -> list[dict]:
    """One pass over the answerable questions. `provenance` (chunking, question-file
    hash, commit) is copied into every row; time and load are taken as the pass starts."""
    retrieve(index, questions[0]["question"])  # warm up models and caches, not timed
    base = {**(provenance or {}), **stamp()}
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
    out = ROOT / "results" / "raw" / "retrieval" / f"{index.corpus}__{name}__{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="vault-S")
    parser.add_argument("--embedder", default="bge-base")
    parser.add_argument("--methods", nargs="*")
    args = parser.parse_args()
    index = build_index(args.corpus, *CHUNK, args.embedder)
    questions = load_questions(args.corpus)
    provenance = {"chunk": list(CHUNK), "child": list(CHILD),
                  "questions_sha": questions_sha(args.corpus), **versions()}
    available = registry(args.corpus, args.embedder)
    print(f"{args.corpus}: {len(index.docs)} docs, {len(index.chunks)} chunks")
    for name in args.methods or list(available):
        rows = run(index, name, available[name](), questions, args.embedder, provenance)
        n = len(rows)
        mean = {m: sum(r[m] for r in rows) / n
                for m in ("recall@5", "complete@5", "mrr", "ndcg@10", "seconds")}
        print(f"{name:24s} n={n} " + " ".join(f"{m}={v:.3f}" for m, v in mean.items()))


if __name__ == "__main__":
    main()

"""Retrieval methods that need no LLM call: lexical, dense, hybrid, small-to-big, link graph."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from lrr.embed import embed, rerank
from lrr.retrieval.index import Index

RRF_K = 60
POOL = 30  # candidates taken from each first-stage ranker


@dataclass
class Retrieved:
    docs: list[str]  # ranked document ids, duplicates removed
    contexts: list[str]  # the text blocks handed to the generator, best first
    seconds: float = 0.0
    usage: list[dict] = field(default_factory=list)  # LLM calls made while retrieving
    trace: dict = field(default_factory=dict)
    # The document behind each context, aligned with `contexts`. Chunk methods can
    # show two chunks of one note, so these can cover fewer notes than docs[:k].
    context_docs: list[str] = field(default_factory=list)


def show(index: Index, chunk_ids: list[int]) -> list[str]:
    return [f"[{index.chunks[i].doc}]\n{index.chunks[i].text}" for i in chunk_ids]


def ranked_docs(index: Index, chunk_ids: list[int]) -> list[str]:
    return list(dict.fromkeys(index.chunks[i].doc for i in chunk_ids))


def chunk_result(index: Index, hits: list[int], k: int, depth: int,
                 trace: dict | None = None) -> Retrieved:
    """Documents ranked over every hit, and the top k chunks as contexts."""
    return Retrieved(ranked_docs(index, hits)[:depth], show(index, hits[:k]),
                     trace=trace or {}, context_docs=[index.chunks[i].doc for i in hits[:k]])


def query_vector(index: Index, text: str) -> np.ndarray:
    return embed([text], index.embedder, query=True, cache=False)[0]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion (Cormack et al., 2009)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def _timed(fn: Callable[[Index, str, int, int], Retrieved]):
    def wrapper(index: Index, question: str, k: int = 5, depth: int = 10) -> Retrieved:
        start = time.perf_counter()
        result = fn(index, question, k, depth)
        result.seconds = time.perf_counter() - start
        return result
    wrapper.__name__ = fn.__name__
    return wrapper


@_timed
def bm25(index: Index, question: str, k: int, depth: int) -> Retrieved:
    hits = [i for i, _ in index.bm25(question, depth * 3)]
    return chunk_result(index, hits, k, depth)


@_timed
def dense(index: Index, question: str, k: int, depth: int) -> Retrieved:
    hits = [i for i, _ in index.dense(query_vector(index, question), depth * 3)]
    return chunk_result(index, hits, k, depth)


def fused(index: Index, question: str, pool: int = POOL,
          qv: np.ndarray | None = None) -> list[tuple[int, float]]:
    """BM25 and dense, `pool` each, fused. Pass `qv` when the caller needs the query
    vector again, so the question is embedded once and timings stay comparable."""
    lexical = [i for i, _ in index.bm25(question, pool)]
    vector = query_vector(index, question) if qv is None else qv
    semantic = [i for i, _ in index.dense(vector, pool)]
    return rrf([lexical, semantic])


@_timed
def hybrid(index: Index, question: str, k: int, depth: int) -> Retrieved:
    """BM25 + dense with reciprocal rank fusion, no reranker."""
    hits = [i for i, _ in fused(index, question)]
    return chunk_result(index, hits, k, depth)


def _rerank(index: Index, question: str, candidates: list[int]) -> list[int]:
    scores = rerank(question, [index.chunks[i].text for i in candidates])
    order = np.argsort(-scores, kind="stable")
    return [candidates[int(j)] for j in order]


def _pool(index: Index, candidates: list[int]) -> dict:
    """What the reranker was offered: the notes behind its candidate chunks, in pool
    order, and how many chunks there were. A final score below the pool's coverage of
    the evidence is the reranker's doing; a pool without the evidence is the first
    stage's. `lrr.run_retrieval.pool` scores it."""
    return {"pool": ranked_docs(index, candidates), "candidates": len(candidates)}


def make_hybrid_rerank(pool: int = POOL) -> Callable[..., Retrieved]:
    """BM25 + dense, fused, then the top `pool` reranked by a cross-encoder.

    Each first-stage ranker also contributes `pool` chunks: with 30 each the fused
    list can hold at most 60, too few for a pool of 80. A pool of 80 matches the
    candidate budget of graph_expand, so that comparison isolates the links.
    """

    @_timed
    def hybrid_rerank(index: Index, question: str, k: int, depth: int) -> Retrieved:
        candidates = [i for i, _ in fused(index, question, pool)][:pool]
        hits = _rerank(index, question, candidates)
        return chunk_result(index, hits, k, depth, _pool(index, candidates))

    return hybrid_rerank


hybrid_rerank = make_hybrid_rerank(POOL)
hybrid_rerank_p80 = make_hybrid_rerank(80)


def make_parent_doc(children: Index) -> Callable[..., Retrieved]:
    """Small-to-big: search small chunks, hand the generator the whole parent document."""

    @_timed
    def parent_doc(index: Index, question: str, k: int, depth: int) -> Retrieved:
        hits = [i for i, _ in children.dense(query_vector(children, question), depth * 6)]
        docs = list(dict.fromkeys(children.chunks[i].doc for i in hits))[:depth]
        return Retrieved(docs, [f"[{d}]\n{index.docs[d]}" for d in docs[:k]],
                         context_docs=docs[:k])

    return parent_doc


def _seed_docs(index: Index, question: str, count: int,
               qv: np.ndarray | None = None) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for chunk_id, score in fused(index, question, qv=qv):
        doc = index.chunks[chunk_id].doc
        scores[doc] = max(scores.get(doc, 0.0), score)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:count]


def make_graph_expand(backlinks: bool = True, seeds: int = 5,
                      budget: int = 80) -> Callable[..., Retrieved]:
    """Hybrid seeds, plus the notes they link to (and from), reranked by a cross-encoder."""

    @_timed
    def graph_expand(index: Index, question: str, k: int, depth: int) -> Retrieved:
        assert index.vault is not None, "link-graph retrieval needs a vault"
        seed_docs = [d for d, _ in _seed_docs(index, question, seeds)]
        notes = list(seed_docs)
        for doc in seed_docs:
            notes += [n for n in index.vault.neighbours(doc, backlinks) if n not in notes]
        candidates = [i for n in notes for i in index.by_doc.get(n, [])][:budget]
        hits = _rerank(index, question, candidates)
        # `linked` is every note within one link of a seed, before the budget cuts
        # the pool, so the two can be told apart.
        return chunk_result(index, hits, k, depth,
                            {"seeds": seed_docs, "linked": notes, **_pool(index, candidates)})

    return graph_expand


def _adjacency(index: Index) -> tuple[list[str], sp.csr_matrix]:
    """Column-stochastic matrix of the undirected link graph (links and backlinks),
    built once per index and kept on it."""
    if "adjacency" not in index.cache:
        assert index.vault is not None
        titles = list(index.vault.notes)
        position = {t: i for i, t in enumerate(titles)}
        rows, cols = [], []
        for title, note in index.vault.notes.items():
            for target in note.links:
                rows += [position[title], position[target]]
                cols += [position[target], position[title]]
        matrix = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(len(titles), len(titles)))
        matrix.data[:] = 1.0
        degree = np.asarray(matrix.sum(axis=0)).ravel()
        degree[degree == 0] = 1.0
        index.cache["adjacency"] = (titles, sp.csr_matrix(matrix @ sp.diags(1.0 / degree)))
    return index.cache["adjacency"]


def make_graph_ppr(restart: float = 0.5, seeds: int = 10,
                   iterations: int = 30) -> Callable[..., Retrieved]:
    """Personalized PageRank over the link graph, restarted at the hybrid seeds.

    The idea follows HippoRAG (Gutierrez et al., 2024), with the vault's own
    wiki-links in place of an LLM-extracted knowledge graph.
    """

    @_timed
    def graph_ppr(index: Index, question: str, k: int, depth: int) -> Retrieved:
        titles, transition = _adjacency(index)
        position = {t: i for i, t in enumerate(titles)}
        qv = query_vector(index, question)
        seed_docs = _seed_docs(index, question, seeds, qv)
        start = np.zeros(len(titles))
        for doc, score in seed_docs:
            start[position[doc]] = score
        start /= start.sum()
        rank = start.copy()
        for _ in range(iterations):
            rank = restart * start + (1 - restart) * (transition @ rank)
        order = np.argsort(-rank, kind="stable")[:depth]
        docs = [titles[int(i)] for i in order]
        best = [max(index.by_doc[d], key=lambda i: float(index.vectors[i] @ qv))
                for d in docs[:k]]
        return Retrieved(docs, show(index, best), trace={"seeds": [d for d, _ in seed_docs]},
                         context_docs=docs[:k])

    return graph_ppr

"""One `Index` per retrieval cell, made beside the base index and never by changing it.

A cell changes the vectors and the embedder name (which picks the query prefix inside
the published methods). The `all` arm also puts the headed text in the chunks, so the
keyword index, the reranker and the contexts see it; it gets its own FTS5 table. The
methods are the published functions, called with their defaults.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping

import numpy as np

from lrr.next.embed_gap.settings import MODEL_OF, Cell
from lrr.next.embed_gap.text import headed_chunks
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_fts
from lrr.retrieval.methods import Retrieved


def model_of(cell: Cell) -> str:
    """The embedder name the cell's questions are embedded under."""
    return MODEL_OF[cell.query]


def cell_index(base: Index, cell: Cell, vectors: np.ndarray, docs: Mapping[str, str]) -> Index:
    """A new index with the cell's vectors and embedder; the link graph and the note
    texts are shared, read only. The derived cache starts empty."""
    if len(vectors) != len(base.chunks):
        raise ValueError(f"{cell.name}: {len(vectors)} vectors for {len(base.chunks)} chunks")
    if cell.arm == "vec":
        return dataclasses.replace(base, vectors=vectors, embedder=model_of(cell), cache={})
    if cell.arm != "all":
        raise ValueError(f"{cell.name}: unknown arm {cell.arm!r}")
    chunks = headed_chunks(docs, base.chunks)
    return dataclasses.replace(base, vectors=vectors, embedder=model_of(cell), chunks=chunks,
                               fts=build_fts(chunks), cache={})


def retrievers(cell: Cell) -> dict[str, Callable[..., Retrieved]]:
    """The published methods the cell runs, in the cell's order."""
    published: dict[str, Callable[[], Callable[..., Retrieved]]] = {
        "dense": lambda: methods.dense,
        "hybrid_rerank": lambda: methods.hybrid_rerank,
        "graph_expand": lambda: methods.make_graph_expand(backlinks=True),
    }
    return {name: published[name]() for name in cell.methods}


def shifted_dense(index: Index, qv: np.ndarray, k: int = 5, depth: int = 10) -> Retrieved:
    """The body of `methods.dense` with the query vector supplied, for the shifted
    questions, which no text embeds to."""
    hits = [i for i, _ in index.dense(qv, depth * 3)]
    return methods.chunk_result(index, hits, k, depth)

"""The one module of store_ops that imports `lrr.bench.data`: the vectors and
questions of the published storage benchmark, loaded from the embedding cache only,
with the chunk metadata, the evidence, the load order and the worker bundle.

`lrr.embed.embed` returns the cached vectors when they exist and otherwise loads a
model and embeds. A cache miss here would mean different vectors from the published
benchmark's, so `refuse_embedding` makes the model loader raise instead.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from lrr import embed
from lrr.bench.data import QUESTIONS, BenchData, load
from lrr.corpus import load_questions
from lrr.next.store_ops.meta import ChunkMeta, chunk_meta, load_order
from lrr.next.store_ops.settings import K
from lrr.vault.build import make


@dataclass(frozen=True)
class Inputs:
    size: str
    data: BenchData
    meta: ChunkMeta
    questions: list[dict]  # aligned with data.query_vectors
    evidence: list[list]  # each question's evidence groups; empty when unanswerable
    order: np.ndarray  # the load order of every store

    @property
    def ids(self) -> list[str]:
        return [q["id"] for q in self.questions]


@contextmanager
def refuse_embedding() -> Iterator[None]:
    """Make `lrr.embed` raise if it would load a model (a cache miss)."""
    original = embed._model

    def refuse(name: str):
        raise RuntimeError(f"embedding cache miss for {name}: store_ops reads cached "
                           "vectors only")

    embed._model = refuse  # type: ignore[assignment]
    try:
        yield
    finally:
        embed._model = original


def load_inputs(size: str, limit: int | None = None) -> Inputs:
    """Vectors, the first `limit` questions (all when None), metadata and load order."""
    with refuse_embedding():
        data = load(size)
    questions = load_questions(QUESTIONS)
    if len(questions) != len(data.queries):
        raise ValueError("question file and query vectors differ in length")
    if limit is not None:
        questions = questions[:limit]
        data = replace(data, queries=data.queries[:limit],
                       query_vectors=data.query_vectors[:limit], kth=data.kth[:limit])
    _, notes, _ = make(size)
    meta = chunk_meta(data.docs, notes)
    return Inputs(size=size, data=data, meta=meta, questions=questions,
                  evidence=[q["evidence"] for q in questions],
                  order=load_order(len(data.vectors)))


def write_bundle(inputs: Inputs, root: Path, update: np.ndarray,
                 update_from: np.ndarray) -> Path:
    """What worker processes read instead of importing the vault and the model code:
    the question vectors, every row's vector by id, the update permutation and k."""
    folder = root / "bundle"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "queries.npy", inputs.data.query_vectors)
    np.save(folder / "vectors.npy", inputs.data.vectors)
    np.save(folder / "update.npy", np.asarray(update, dtype=np.int64))
    np.save(folder / "update_from.npy", np.asarray(update_from, dtype=np.int64))
    (folder / "settings.json").write_text(json.dumps({"k": K, "size": inputs.size}) + "\n")
    return folder

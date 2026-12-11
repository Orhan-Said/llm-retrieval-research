"""The retrieval index and method registry of a vault folder.

`lrr.retrieval.index.build_index` and `lrr.run_retrieval.registry` take a corpus name
and refuse any name outside `lrr.corpus.CORPORA`, which stays closed. These build the
same index from any folder (documents keyed by file stem, as `load_documents` keys
them) and the same nine methods, with parent_doc's child index from the same folder.
Each build step is timed once, to document the runtime only.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from lrr.corpus import chunk_documents
from lrr.embed import embed
from lrr.next.same_subject.plan import read_notes
from lrr.next.same_subject.settings import CHILD, CHUNK, EMBEDDER
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_fts
from lrr.retrieval.methods import Retrieved
from lrr.vault.parse import load_vault

Factory = Callable[[], Callable[..., Retrieved]]


def _step(steps: list[dict], name: str, start: float, items: int) -> None:
    steps.append({"step": name, "repeat": 0, "seconds": time.perf_counter() - start,
                  "items": items})


def timed_index(label: str, root: Path, size: int = CHUNK[0], overlap: int = CHUNK[1],
                embedder: str = EMBEDDER, cache: bool = True, graph: bool = True,
                suffix: str = "") -> tuple[Index, list[dict]]:
    """The index of the vault at `root` and the time of each build step. `cache` False
    neither reads nor writes the embedding cache (a trial)."""
    steps: list[dict] = []
    start = time.perf_counter()
    docs = read_notes(root)
    if not suffix:
        _step(steps, "read", start, len(docs))
    start = time.perf_counter()
    chunks = chunk_documents(docs, size, overlap)
    _step(steps, f"chunk{suffix}", start, len(chunks))
    start = time.perf_counter()
    vectors = embed([c.text for c in chunks], embedder, cache=cache)
    _step(steps, f"embed{suffix}", start, len(chunks))
    start = time.perf_counter()
    fts = build_fts(chunks)
    if not suffix:
        _step(steps, "keyword_index", start, len(chunks))
    vault = None
    if graph:
        start = time.perf_counter()
        vault = load_vault(root)
        _step(steps, "link_graph", start, len(vault.notes))
    by_doc: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        by_doc.setdefault(chunk.doc, []).append(i)
    return Index(label, docs, chunks, vectors, embedder, fts, vault, by_doc), steps


def variant_index(label: str, root: Path, size: int = CHUNK[0], overlap: int = CHUNK[1],
                  embedder: str = EMBEDDER, cache: bool = True) -> Index:
    return timed_index(label, root, size, overlap, embedder, cache)[0]


def variant_registry(label: str, root: Path, embedder: str = EMBEDDER, cache: bool = True,
                     steps: list[dict] | None = None) -> dict[str, Factory]:
    """The methods of `lrr.run_retrieval.registry` for a vault, in its order. The child
    index of parent_doc is built when that method is first made, and its steps are
    added to `steps`."""

    def parent_doc() -> Callable[..., Retrieved]:
        children, timed = timed_index(label, root, *CHILD, embedder, cache, graph=False,
                                      suffix="_small")
        if steps is not None:
            steps.extend(timed)
        return methods.make_parent_doc(children)

    return {
        "bm25": lambda: methods.bm25,
        "dense": lambda: methods.dense,
        "hybrid": lambda: methods.hybrid,
        "hybrid_rerank": lambda: methods.hybrid_rerank,
        "hybrid_rerank_p80": lambda: methods.hybrid_rerank_p80,
        "parent_doc": parent_doc,
        "graph_expand": lambda: methods.make_graph_expand(backlinks=True),
        "graph_expand_outlinks": lambda: methods.make_graph_expand(backlinks=False),
        "graph_ppr": lambda: methods.make_graph_ppr(),
    }

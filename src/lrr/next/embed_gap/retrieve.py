"""Retrieval rows of every cell, and the reproduction of today's setting.

A row has every field of a row of `lrr.run_retrieval.run`, computed by the same
scoring functions, plus the cell's own fields. `run_retrieval.run` itself is not
called because it writes into the published folder. Cells run grouped by the model
their questions are embedded with, since `lrr.embed._model` keeps two models loaded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from lrr.corpus import (
    Chunk,
    chunk_documents,
    count_tokens,
    load_documents,
    load_questions,
    questions_sha,
)
from lrr.next import common
from lrr.next.embed_gap.cells import cell_index, model_of, retrievers, shifted_dense
from lrr.next.embed_gap.settings import (
    CHILD,
    CHUNK,
    EMBEDDER,
    MODEL_ORDER,
    REPRO_FIELDS,
    REPRO_TOLERANCE,
    SEARCH_TEXT,
    SHIFTED_SEARCH,
    SLUG,
    Cell,
)
from lrr.next.embed_gap.vectors import (
    cache_file,
    centroid_shift,
    embed_cached,
    later_only,
    passage_vectors,
)
from lrr.retrieval.index import Index, build_index
from lrr.retrieval.methods import Retrieved
from lrr.retrieval.provenance import stamp
from lrr.run_retrieval import pool, score, shown

Retriever = Callable[..., Retrieved]
Passages = dict[str, tuple[np.ndarray, str, bool]]


def ordered(cells: Sequence[Cell], size: str) -> list[Cell]:
    """The cells that run at `size`, grouped by query model in MODEL_ORDER."""
    return [cell for model in MODEL_ORDER for cell in cells
            if size in cell.sizes and model_of(cell) == model]


def shifted(vectors: Mapping[str, np.ndarray]) -> Retriever:
    """A retriever for the shifted questions: their vectors were made beforehand."""
    def dense_shifted(index: Index, question: str, k: int = 5, depth: int = 10) -> Retrieved:
        return shifted_dense(index, vectors[question], k, depth)
    return dense_shifted


def run_cell(index: Index, cell: Cell, method: str, retrieve: Retriever,
             questions: Sequence[dict], base: dict, passage: tuple[str, bool]) -> list[dict]:
    """One pass over the answerable questions; writes nothing. `base` carries the
    chunking, the question-file hash and the code version; time and load are taken
    as the pass starts, after one untimed warm-up as in the published run. A
    diagnostic cell's rows name no method (see `SHIFTED_SEARCH`)."""
    retrieve(index, questions[0]["question"])
    fields = {**base, **stamp(), "cell": cell.name, "query_variant": cell.query,
              "passage_variant": cell.passage, "arm": cell.arm, "passage_cache": passage[0],
              "cache_hit": passage[1]}
    label = {"method": None, "search": SEARCH_TEXT} if cell.diagnostic else {"method": method}
    rows = []
    for q in questions:
        if not q["evidence"]:
            continue
        result = retrieve(index, q["question"])
        rows.append({"corpus": index.corpus, **label, "embedder": index.embedder,
                     "id": q["id"], "type": q["type"], "subtype": q["subtype"],
                     "docs": result.docs,
                     "seconds": None if cell.diagnostic else result.seconds,
                     "context_tokens": sum(count_tokens(c) for c in result.contexts),
                     **score(result, q["evidence"]), **shown(method, result, q["evidence"]),
                     **pool(result, q["evidence"]),
                     **({"trace": result.trace} if result.trace else {}), **fields})
    return rows


def reproduce(size: str, method: str, rows: list[dict]) -> dict:
    """Today's setting re-run at this code against the published rows."""
    corpus = f"vault-{size}"
    return {"kind": "retrieval", "corpus": corpus, "method": method,
            **common.reproduce_row(common.published(corpus, method), rows, REPRO_FIELDS,
                                   key="id", tolerance=REPRO_TOLERANCE)}


def multi_chunk_ids(chunks: Sequence[Chunk], questions: Sequence[dict]) -> list[str]:
    """Questions with evidence on a note of more than one chunk: the few that a
    heading in the header can help."""
    counts: dict[str, int] = {}
    for chunk in chunks:
        counts[chunk.doc] = counts.get(chunk.doc, 0) + 1
    return [q["id"] for q in questions
            if any(counts.get(doc, 0) > 1 for group in q["evidence"] for doc in group)]


def answerable(questions: Sequence[dict], limit: int | None) -> list[dict]:
    kept = [q for q in questions if q["evidence"]]
    return kept if limit is None else kept[:limit]


def _passages(base: Index, rule: str, have: Passages, write: bool) -> Passages:
    """`have` with the vectors of `rule` added (a new dict). PHm is assembled from the
    P0 and PH vectors already made, so XL headed chunks are embedded once."""
    if rule in have:
        return have
    if rule == "PHm":
        with_ph = _passages(base, "PH", have, write)
        plain, headed = with_ph["P0"], with_ph["PH"]
        made = (later_only(base.chunks, plain[0], headed[0]), f"{plain[1]}|{headed[1]}",
                plain[2] and headed[2])
        return {**with_ph, rule: made}
    return {**have, rule: passage_vectors(base.docs, base.chunks, rule, write)}


def base_index(corpus: str, write: bool) -> Index:
    """The published index, from the published vector cache. Without `write` a
    missing cache file stops the run instead of being written under data/."""
    if not write:
        chunks = chunk_documents(load_documents(corpus), *CHUNK)
        path = cache_file([c.text for c in chunks], EMBEDDER, False)
        if not path.exists():
            raise FileNotFoundError(f"{corpus}: no cached passage vectors at {path}")
    return build_index(corpus, *CHUNK, EMBEDDER)


def run_size(size: str, cells: Sequence[Cell], versions: dict, limit: int | None = None,
             write: bool = False) -> list[dict]:
    """Every cell at one size: one raw file per cell and method."""
    corpus = f"vault-{size}"
    base = base_index(corpus, write)
    questions = load_questions(corpus)
    asked = answerable(questions, limit)
    multi = multi_chunk_ids(base.chunks, questions)
    common.write_rows(SLUG, f"multichunk__{corpus}",
                      [{"corpus": corpus, "id": qid, **versions} for qid in multi])
    print(f"{corpus}: {len(base.chunks)} chunks, {len(asked)} questions asked, "
          f"{len(multi)} with evidence on a multi-chunk note", flush=True)
    provenance = {"chunk": list(CHUNK), "child": list(CHILD),
                  "questions_sha": questions_sha(corpus), **versions}
    p0 = cache_file([c.text for c in base.chunks], EMBEDDER, False).name
    passages: Passages = {"P0": (base.vectors, p0, True)}
    rows: list[dict] = []
    for cell in ordered(cells, size):
        passages = _passages(base, cell.passage, passages, write)
        vectors, name, hit = passages[cell.passage]
        index = cell_index(base, cell, vectors, base.docs)
        found = ({"dense": shifted(_shifted_questions(questions, vectors, write))}
                 if cell.query == "QS" else retrievers(cell))
        for method, retrieve in found.items():
            out = run_cell(index, cell, method, retrieve, asked, provenance, (name, hit))
            label = SHIFTED_SEARCH if cell.diagnostic else method
            common.write_rows(SLUG, f"retrieval__{corpus}__{cell.name}__{label}", out)
            mean = sum(r["recall@5"] for r in out) / len(out)
            print(f"  {cell.name:10s} {label:14s} n={len(out)} recall@5={mean:.3f} "
                  f"cache={'hit' if hit else 'new'}", flush=True)
            rows += out
    return rows


def _shifted_questions(questions: Sequence[dict], passages: np.ndarray,
                       write: bool) -> dict[str, np.ndarray]:
    """QS vectors of every question, shifted with all 180 questions and the passage
    variant at hand, keyed by question text."""
    texts = [q["question"] for q in questions]
    if len(set(texts)) != len(texts):
        raise ValueError("two questions share a text; shifted vectors are keyed by text")
    moved = centroid_shift(embed_cached(texts, EMBEDDER, True, write)[0], passages)
    return dict(zip(texts, moved, strict=True))

"""The kinds of query the probe asks of one build.

Kind of query and relative contrast are nearly collinear in the published probe, so
besides the questions under each query variant and the published chunk kinds, the
probe asks kinds that move one property at a time: held-out chunks moved by the
questions' mean offset (`held-out+offset`), held-out chunks mixed with a random
orthogonal direction, which lowers contrast and keeps the offset (`held-out~a`), and
foreign passages from MuSiQue. Each kind is asked against the exact top ten of its
own vectors over the indexed rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from lrr.bench.data import BenchData, exact_kth
from lrr.bench.probe_ann import Split
from lrr.next.embed_gap.settings import PERTURB_GRID, PERTURB_SEED
from lrr.next.embed_gap.vectors import centroid_shift, perturb, shift_by

QUESTION_VARIANTS = ("QI", "Q0", "QS")


@dataclass(frozen=True)
class Kind:
    """One kind of query: its vectors and exact answers (`data`), the own row of each
    in-index query, the query variant of a question kind, the `a` of a perturbed kind,
    and the id of each query (question id or corpus row number)."""

    name: str
    data: BenchData
    own: list[int] | None
    query_variant: str | None
    perturb: float | None
    ids: list


def asking(indexed: BenchData, vectors: np.ndarray, labels: Sequence[str]) -> BenchData:
    """The indexed rows asked with `vectors`, with their own exact answers."""
    vectors = np.asarray(vectors, dtype=np.float32)
    return replace(indexed, queries=list(labels), query_vectors=vectors,
                   kth=exact_kth(indexed.vectors, vectors))


def question_kinds(parts: Split, questions: Mapping[str, np.ndarray],
                   ids: Sequence) -> list[Kind]:
    """The questions under QI, Q0 and QS (QI shifted by the centroid difference of
    this passage variant)."""
    indexed = parts.indexed
    by_variant = {**questions, "QS": centroid_shift(questions["QI"], indexed.vectors)}
    return [Kind(f"questions/{v}", asking(indexed, by_variant[v], indexed.queries), None, v,
                 None, list(ids)) for v in QUESTION_VARIANTS]


def mechanism_kinds(parts: Split, qi: np.ndarray) -> list[Kind]:
    """Held-out chunks moved by the questions' offset, and mixed with random directions
    at every value of the grid (the same direction per chunk for every value)."""
    indexed, held = parts.indexed, parts.held_out
    offset = np.asarray(qi, dtype=np.float64).mean(axis=0) - indexed.vectors.mean(axis=0)
    out = [Kind("held-out+offset", asking(indexed, shift_by(held.query_vectors, offset),
                                         held.queries), None, None, None,
                list(parts.held_out_ids))]
    for a in PERTURB_GRID:
        mixed = perturb(held.query_vectors, a, PERTURB_SEED)
        out.append(Kind(f"held-out~{a}", asking(indexed, mixed, held.queries), None, None,
                        a, list(parts.held_out_ids)))
    return out


def probe_kinds(parts: Split, passage: str, questions: Mapping[str, np.ndarray],
                foreign: np.ndarray | None, foreign_ids: Sequence,
                question_ids: Sequence | None = None) -> list[Kind]:
    """11 kinds on `P0` builds, the first five on `PH` builds (the mechanism question
    is answered on today's index). `foreign` is left out when None."""
    if (foreign is None) != (not foreign_ids) or (
            foreign is not None and len(foreign) != len(foreign_ids)):
        raise ValueError("foreign vectors and foreign ids must come together, one id each")
    ids = list(range(len(parts.indexed.queries))) if question_ids is None else question_ids
    out = [*question_kinds(parts, questions, ids),
           Kind("held-out", parts.held_out, None, None, None, list(parts.held_out_ids)),
           Kind("in-index", parts.in_index, list(parts.own), None, None,
                list(parts.in_index_ids))]
    if passage != "P0":
        return out
    out += mechanism_kinds(parts, questions["QI"])
    if foreign is not None:
        labels = [str(i) for i in foreign_ids]
        out.append(Kind("foreign", asking(parts.indexed, foreign, labels), None, None, None,
                        list(foreign_ids)))
    return out

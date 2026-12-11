"""Chunk metadata, filter masks, the exact filtered answer and how a store's answer is
scored against it, the lift of a filter, and the load order.

The division of a note comes from the vault generator (`lrr.vault.build.make`), not
from its frontmatter, which does not carry it; every row and caption that uses the
scope filters says so. Type, severity and year come from the frontmatter the
generator writes. This module imports no model code, so worker processes may use it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lrr.next.store_ops.settings import EQUIV_MARGIN, FIELDS, LOAD_SEED, ROOT, Filter, K
from lrr.vault.notes import Note

__all__ = ["ROOT", "ChunkMeta", "Truth", "chunk_meta", "equivalent", "filtered_recall",
           "filtered_truth", "lift", "load_order", "mask"]

SCORE_TOLERANCE = 1e-5  # as BenchData.recall: a row at the k-th score counts as found


@dataclass(frozen=True)
class ChunkMeta:
    """One entry per chunk (or row), aligned with the vectors."""

    division: np.ndarray  # int, from the generator
    type: np.ndarray  # str
    severity: np.ndarray  # str, "" when absent
    year: np.ndarray  # int, 0 when absent

    def __len__(self) -> int:
        return len(self.division)

    def take(self, rows: np.ndarray) -> ChunkMeta:
        """The metadata of these rows, in this order (a new object)."""
        return ChunkMeta(self.division[rows], self.type[rows], self.severity[rows],
                         self.year[rows])

    def field(self, name: str) -> np.ndarray:
        if name not in FIELDS:
            raise ValueError(f"unknown metadata field {name!r}")
        return getattr(self, name)

    def row(self, i: int) -> dict[str, int | str]:
        return {"division": int(self.division[i]), "type": str(self.type[i]),
                "severity": str(self.severity[i]), "year": int(self.year[i])}


def _year(note: Note) -> int:
    date = note.frontmatter.get("date")
    return int(str(date)[:4]) if date else 0


def chunk_meta(docs: list[str], notes: list[Note]) -> ChunkMeta:
    """Metadata of each chunk from the note it came from. `docs` is the note title of
    each chunk (BenchData.docs). Titles are unique (`make` raises otherwise), so the
    title is a safe key; a title the generator does not know stops the run."""
    by_title = {n.title: n for n in notes}
    missing = sorted({d for d in docs if d not in by_title})
    if missing:
        raise ValueError(f"titles the generator does not know: {missing[:5]}")
    chosen = [by_title[d] for d in docs]
    return ChunkMeta(division=np.array([n.division for n in chosen], dtype=np.int64),
                     type=np.array([n.type for n in chosen], dtype=str),
                     severity=np.array([str(n.frontmatter.get("severity", "")) for n in chosen],
                                       dtype=str),
                     year=np.array([_year(n) for n in chosen], dtype=np.int64))


def mask(f: Filter, meta: ChunkMeta) -> np.ndarray:
    """Rows that pass every condition of the filter."""
    passed = np.ones(len(meta), dtype=bool)
    for cond in f.conds:
        values = meta.field(cond.field)
        if cond.op == "lt":
            passed &= values < cond.value
        elif cond.op == "ge":
            passed &= values >= cond.value
        elif cond.op == "eq":
            passed &= values == cond.value
        else:
            passed &= np.isin(values, np.array(cond.value))
    return passed


@dataclass(frozen=True)
class Truth:
    kth: np.ndarray  # per query, the score of the last row of the exact filtered answer
    top: np.ndarray  # per query, the exact filtered answer, best first (row numbers)


def filtered_truth(vectors: np.ndarray, queries: np.ndarray, m: np.ndarray,
                   k: int = K) -> Truth:
    """The exact top k among the rows with `m` true. When fewer than k rows pass, the
    answer is all of them (this happens only on toy data and the S trial vault)."""
    rows = np.flatnonzero(m)
    if not len(rows):
        raise ValueError("no row passes the filter")
    depth = min(k, len(rows))
    scores = queries @ vectors[rows].T
    order = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
    kth = np.take_along_axis(scores, order[:, -1:], axis=1)[:, 0]
    return Truth(kth=kth, top=rows[order])


def filtered_recall(vectors: np.ndarray, query: np.ndarray, rows: list[int], kth: float,
                    m: np.ndarray, k: int = K) -> tuple[float, int]:
    """Share of the exact filtered answer found, and the number of returned rows that
    fail the filter (violations, never counted as found). Scored by value, so ties at
    the k-th score cannot lower it; duplicates count once."""
    unique = [r for r in dict.fromkeys(rows) if 0 <= r < len(m)]
    outside = len([r for r in dict.fromkeys(rows) if not (0 <= r < len(m)) or not m[r]])
    passing = [r for r in unique if m[r]]
    found = int((vectors[passing] @ query >= kth - SCORE_TOLERANCE).sum()) if passing else 0
    return found / min(k, int(m.sum())), outside


def lift(queries: np.ndarray, vectors: np.ndarray, m: np.ndarray, top_n: int = 100) -> float:
    """Mean share of each query's unfiltered exact top `top_n` that passes the filter,
    over the filter's share of rows: 1 when the filter is unrelated to the queries."""
    scores = queries @ vectors.T
    top = np.argsort(-scores, axis=1, kind="stable")[:, :top_n]
    share = m[top].mean(axis=1).mean()
    return float(share / m.mean())


def load_order(n: int, seed: int = LOAD_SEED) -> np.ndarray:
    """The order every store loads rows in: one seeded permutation of the ids, so the
    rows of one type folder are not stored next to each other."""
    return np.random.default_rng(seed).permutation(n)


def equivalent(intervals: list[tuple[float, float]], margin: float = EQUIV_MARGIN) -> bool:
    """True when every interval lies inside [-margin, margin]."""
    return bool(intervals) and all(-margin <= low and high <= margin
                                   for low, high in intervals)

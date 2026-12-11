"""How far one ranking agrees with a reference ranking of the same question.

Recall says whether the evidence was found; these say whether the same chunks were
found in the same order, which is what "behaves like FTS5's BM25" needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import fmean

from lrr.next.pg_bm25.settings import NOTES_K, RBO_DEPTH, RBO_P

TOP = 10  # chunks compared by top10_overlap and identical_top10
NOTES_TOP = 5  # notes compared by top5_note_overlap, the depth of recall@5


def overlap_at(a: Sequence, b: Sequence, n: int) -> float:
    """Items shared among the first n of both, over n."""
    return len(set(a[:n]) & set(b[:n])) / n


def rbo(a: Sequence, b: Sequence, p: float) -> float:
    """Extrapolated rank-biased overlap (Webber, Moffat and Zobel 2010, eq. 32) of two
    lists cut to the shorter length. Two empty lists agree fully, one empty list not
    at all."""
    depth = min(len(a), len(b))
    if depth == 0:
        return 1.0 if not a and not b else 0.0
    seen_a: set = set()
    seen_b: set = set()
    shared = 0
    total = 0.0
    for d in range(1, depth + 1):
        x, y = a[d - 1], b[d - 1]
        shared += (x in seen_b) + (y in seen_a) + (x == y)
        seen_a.add(x)
        seen_b.add(y)
        total += shared / d * p**d
    return shared / depth * p**depth + (1 - p) / p * total


def identical_prefix(a: Sequence, b: Sequence, n: int) -> bool:
    return list(a[:n]) == list(b[:n])


def agreement_row(rows: list[dict], reference_rows: list[dict]) -> dict:
    """Means over the questions both have, from rows with `id`, `chunks` and `notes`."""
    ref = {row["id"]: row for row in reference_rows}
    pairs = [(row, ref[row["id"]]) for row in rows if row["id"] in ref]
    if not pairs:
        return {"questions": 0}
    return {"questions": len(pairs),
            "top10_overlap": fmean(overlap_at(r["chunks"], f["chunks"], TOP) for r, f in pairs),
            "top5_note_overlap": fmean(overlap_at(r["notes"][:NOTES_K], f["notes"][:NOTES_K],
                                                  NOTES_TOP) for r, f in pairs),
            "rbo30": fmean(rbo(r["chunks"][:RBO_DEPTH], f["chunks"][:RBO_DEPTH], RBO_P)
                           for r, f in pairs),
            "identical_top10": fmean(float(identical_prefix(r["chunks"], f["chunks"], TOP))
                                     for r, f in pairs)}


def overlaps(rows: list[dict], reference_rows: list[dict]) -> list[float]:
    """Per-question top10_overlap, for its interval."""
    ref = {row["id"]: row for row in reference_rows}
    return [overlap_at(r["chunks"], ref[r["id"]]["chunks"], TOP) for r in rows
            if r["id"] in ref]

"""Per-query geometry by exact NumPy over the indexed rows: how near the nearest rows
are, how much they stand out from the rest, and where a kind's vectors lie.

`rc10` is relative contrast: the mean distance to every indexed row divided by the
distance to the tenth nearest. `lid_k` is the maximum-likelihood local intrinsic
dimension over the k nearest positive distances. An in-index query's own row is left
out of every measure. Distances use the norms of the vectors, not 2 - 2 cos, so an
exact duplicate stored as float32 comes out at distance 0 and is counted apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy import stats as scipy_stats

from lrr.next.embed_gap.kinds import Kind
from lrr.next.embed_gap.settings import LID_SWEEP, RC_K, TWIN, ZERO_DIST

CHUNK_KINDS = ("held-out", "in-index", "foreign")  # kinds whose vectors are real passages


def distances(sims: np.ndarray, query_norm: float | np.ndarray = 1.0,
              row_norms: float | np.ndarray = 1.0) -> np.ndarray:
    """Euclidean distances from inner products and squared norms (1 for unit vectors,
    which gives sqrt(2 - 2 cos))."""
    squared = np.asarray(query_norm) + np.asarray(row_norms) - 2.0 * np.asarray(sims)
    return np.sqrt(np.clip(squared, 0.0, None))


def drop_zero(d: np.ndarray) -> tuple[np.ndarray, int]:
    """Distances above ZERO_DIST, and how many were at or below it."""
    zero = d <= ZERO_DIST
    return d[~zero], int(zero.sum())


def lid_mle(d: np.ndarray) -> float:
    """-1 / mean(log(d_i / d_k)) over the given nearest positive distances, the k-th
    (largest) included."""
    nearest = np.sort(np.asarray(d, dtype=np.float64))
    return float(-1.0 / np.mean(np.log(nearest / nearest[-1])))


def relative_contrast(vectors: np.ndarray, query: np.ndarray, k: int = RC_K,
                      own: int | None = None) -> float:
    """Mean distance to every row (own row left out) over the distance to the k-th."""
    rows = np.asarray(vectors, dtype=np.float64)
    q = np.asarray(query, dtype=np.float64)
    d = distances(rows @ q, float(q @ q), (rows * rows).sum(axis=1))
    if own is not None:
        d = np.delete(d, own)
    return float(d.mean() / np.sort(d)[k - 1])


def centroid_stats(kind_vectors: np.ndarray, passages: np.ndarray) -> dict[str, float]:
    """Direction (cosine) and length of the gap between a kind's mean and the mean of
    the indexed rows. The cosine is the offset measure: mixing in random directions
    shortens a kind's mean, which widens the gap without moving its direction."""
    mk = np.asarray(kind_vectors, dtype=np.float64).mean(axis=0)
    mp = np.asarray(passages, dtype=np.float64).mean(axis=0)
    return {"centroid_cos": float(mk @ mp / (np.linalg.norm(mk) * np.linalg.norm(mp))),
            "centroid_gap": float(np.linalg.norm(mk - mp))}


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    found = scipy_stats.spearmanr(x, y)
    return float(found.statistic)  # pyright: ignore[reportAttributeAccessIssue]


def query_row(sims: np.ndarray, d: np.ndarray, k: int, sweep: Sequence[int]) -> dict:
    """Measures of one query from its inner products and distances to every row."""
    top = np.sort(sims)[::-1]
    positive, zero = drop_zero(d)
    nearest = np.sort(positive)[:max(sweep)]
    return {"top1_sim": float(top[0]), "kth_sim": float(top[k - 1]),
            "rc10": float(d.mean() / np.sort(d)[k - 1]),
            **{f"lid{n}": lid_mle(nearest[:n]) for n in sweep}, "zero_distances": zero}


def geometry_rows(indexed: np.ndarray, kinds: Sequence[Kind], passage: str, corpus: str,
                  positions: Mapping, k: int = RC_K,
                  sweep: Sequence[int] = LID_SWEEP) -> list[dict]:
    """One row per query of every kind, then one row per kind with its centroid."""
    rows = np.asarray(indexed, dtype=np.float64)
    row_norms = (rows * rows).sum(axis=1)
    out: list[dict] = []
    for kind in kinds:
        queries = np.asarray(kind.data.query_vectors, dtype=np.float64)
        sims = queries @ rows.T
        chunk_kind = kind.query_variant is None and kind.name != "foreign"
        common = {"corpus": corpus, "passage_variant": passage, "queries": kind.name,
                  "query_variant": kind.query_variant, "perturb": kind.perturb}
        for i, qid in enumerate(kind.ids):
            keep = np.ones(len(rows), dtype=bool)
            if kind.own is not None:
                keep[kind.own[i]] = False
            d = distances(sims[i], float(queries[i] @ queries[i]), row_norms)
            measured = query_row(sims[i][keep], d[keep], k, sweep)
            out.append({**common, "query_id": qid,
                        "position": positions.get(qid) if chunk_kind else None,
                        "twin": measured["top1_sim"] > TWIN if kind.name in CHUNK_KINDS
                        else None, **measured})
        out.append({**common, "kind_row": True, "n": len(kind.ids),
                    **centroid_stats(queries, rows)})
    return out

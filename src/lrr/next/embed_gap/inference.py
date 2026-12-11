"""The tests behind the probe's verdicts.

Per-query recall of one kind on one store and setting is an array of shape (builds,
queries). HNSW builds are not deterministic, so build noise must be in every
interval: the bootstrap resamples builds and queries together. Kinds asked on the
same builds share the build draws (paired); passage variants have their own builds,
so theirs are drawn apart, and their p comes from permuting the build means.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np

from lrr.next.embed_gap.settings import DRAWS, EQUIV, MATCH_TOL, SEED


def _counts(rng: np.random.Generator, size: int, draws: int) -> np.ndarray:
    """How often each of `size` items is picked in each draw of `size` with replacement."""
    picks = rng.integers(0, size, size=(draws, size))
    return np.stack([np.bincount(row, minlength=size) for row in picks]).astype(np.float64)


def _means(values: np.ndarray, builds: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Mean over the drawn builds and queries of every draw, from pick counts."""
    total = builds.sum(axis=1) * queries.sum(axis=1)
    return ((builds @ values) * queries).sum(axis=1) / total


def two_level(a: np.ndarray, b: np.ndarray, paired_builds: bool,
              draws: int = DRAWS) -> dict[str, float]:
    """Mean of a - b, a 95 percent percentile interval from a bootstrap over builds and
    queries, a two-sided p as `lrr.stats.paired_diff` computes it, and the lowest and
    highest difference of build means (build by build when the builds are shared).
    Queries are paired: the same query, or the same pair, in both arrays."""
    first, second = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if first.shape[1] != second.shape[1]:
        raise ValueError("both kinds must have the same queries in the same order")
    if paired_builds and first.shape[0] != second.shape[0]:
        raise ValueError("paired builds need the same number of builds")
    rng = np.random.default_rng(SEED)
    builds_a = _counts(rng, first.shape[0], draws)
    builds_b = builds_a if paired_builds else _counts(rng, second.shape[0], draws)
    queries = _counts(rng, first.shape[1], draws)
    means = _means(first, builds_a, queries) - _means(second, builds_b, queries)
    low, high = np.quantile(means, [0.025, 0.975])
    below, above = int((means <= 0).sum()), int((means >= 0).sum())
    p = min(1.0, 2 * min((below + 1) / (draws + 1), (above + 1) / (draws + 1)))
    a_means, b_means = first.mean(axis=1), second.mean(axis=1)
    if paired_builds:
        per_build = a_means - b_means
        spread = (float(per_build.min()), float(per_build.max()))
    else:
        spread = (float(a_means.min() - b_means.max()), float(a_means.max() - b_means.min()))
    return {"diff": float(first.mean() - second.mean()), "low": float(low), "high": float(high),
            "p": p, "build_diff_min": spread[0], "build_diff_max": spread[1]}


def build_permutation(a_means: Sequence[float], b_means: Sequence[float]) -> float:
    """Share of all splits of the pooled build means into two groups of the original
    sizes whose absolute mean difference is at least the observed one."""
    pooled = np.asarray([*a_means, *b_means], dtype=np.float64)
    size = len(a_means)
    observed = abs(float(np.mean(a_means)) - float(np.mean(b_means)))
    hits = total = 0
    for chosen in combinations(range(len(pooled)), size):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(chosen)] = True
        diff = abs(float(pooled[mask].mean() - pooled[~mask].mean()))
        hits += diff >= observed - 1e-12
        total += 1
    return hits / total


def matched_pairs(a_rc: np.ndarray, b_rc: np.ndarray,
                  tol: float = MATCH_TOL) -> list[tuple[int, int]]:
    """A queries in ascending contrast, each given the unused B query with the nearest
    contrast (ties to the lower row); a pair is kept only within `tol`, and an A query
    without a partner is left out."""
    b = np.asarray(b_rc, dtype=np.float64)
    used = np.zeros(len(b), dtype=bool)
    pairs = []
    for i in np.argsort(np.asarray(a_rc, dtype=np.float64), kind="stable"):
        gaps = np.where(used, np.inf, np.abs(b - a_rc[i]))
        j = int(np.argmin(gaps))
        if gaps[j] <= tol:
            used[j] = True
            pairs.append((int(i), j))
    return pairs


def verdict(low: float, high: float, margin: float = EQUIV) -> dict:
    """A direction needs an interval that excludes 0; 'within the margin' needs the
    whole interval inside plus or minus the margin. Both can hold."""
    direction = "higher" if low > 0 else "lower" if high < 0 else "none"
    return {"direction": direction, "within_margin": bool(-margin < low and high < margin)}


def gap_diff(l_held: np.ndarray, l_q: np.ndarray, m_held: np.ndarray, m_q: np.ndarray,
             draws: int = DRAWS) -> dict[str, float]:
    """(held-out minus questions) on one corpus minus the same on another, with builds
    and each kind's queries resampled independently within each corpus."""
    rng = np.random.default_rng(SEED)

    def gaps(held: np.ndarray, asked: np.ndarray) -> np.ndarray:
        held, asked = np.asarray(held, np.float64), np.asarray(asked, np.float64)
        builds = _counts(rng, held.shape[0], draws)
        return (_means(held, builds, _counts(rng, held.shape[1], draws))
                - _means(asked, builds, _counts(rng, asked.shape[1], draws)))

    diffs = gaps(l_held, l_q) - gaps(m_held, m_q)
    low, high = np.quantile(diffs, [0.025, 0.975])
    observed = (np.mean(l_held) - np.mean(l_q)) - (np.mean(m_held) - np.mean(m_q))
    return {"diff": float(observed), "low": float(low), "high": float(high)}


def gap(held: np.ndarray, asked: np.ndarray, draws: int = DRAWS) -> dict[str, float]:
    """held-out minus questions on one corpus, both asked of the same builds: builds
    drawn once per draw, each kind's queries drawn on their own."""
    rng = np.random.default_rng(SEED)
    held, asked = np.asarray(held, np.float64), np.asarray(asked, np.float64)
    builds = _counts(rng, held.shape[0], draws)
    diffs = (_means(held, builds, _counts(rng, held.shape[1], draws))
             - _means(asked, builds, _counts(rng, asked.shape[1], draws)))
    low, high = np.quantile(diffs, [0.025, 0.975])
    return {"gap": float(held.mean() - asked.mean()), "gap_low": float(low),
            "gap_high": float(high)}

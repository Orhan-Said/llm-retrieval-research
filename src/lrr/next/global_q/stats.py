"""The family-clustered bootstrap of the global_q follow-up.

The 18 corpus-wide questions are not 18 independent units: GT01 asks about the same
root-cause counts as GC07, GT02 and GC09 about the same detection counts as GC08, and
so on. Questions of one fact family are therefore resampled together. Each draw picks
families with replacement and takes the mean over every question of the drawn
families, so a question keeps its weight and a family of three counts three times.
With one question per family this is exactly `lrr.stats.paired_diff`: the same seed,
the same draws, the same p-value rule (each tail counts the observed sample as one
more draw).
"""

from __future__ import annotations

import numpy as np

from lrr.next.global_q.settings import DRAWS
from lrr.stats import SEED, Interval


def _clusters(values: np.ndarray, clusters: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per cluster, in order of first appearance: the sum of its values and its size."""
    if len(clusters) != values.size:
        raise ValueError("one cluster per question is needed")
    names = list(dict.fromkeys(clusters))
    position = {name: i for i, name in enumerate(names)}
    sums, sizes = np.zeros(len(names)), np.zeros(len(names))
    for value, name in zip(values, clusters, strict=True):
        sums[position[name]] += value
        sizes[position[name]] += 1
    return sums, sizes


def _draws(values: np.ndarray, clusters: list[str], draws: int) -> np.ndarray:
    sums, sizes = _clusters(values, clusters)
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, sums.size, size=(draws, sums.size))
    return sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)


def cluster_paired_diff(a: list[float], b: list[float], clusters: list[str],
                        draws: int = DRAWS, level: float = 0.95) -> dict[str, float]:
    """Mean of a - b over the same questions, its family-clustered interval, and a
    two-sided bootstrap p-value."""
    first, second = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if first.shape != second.shape:
        raise ValueError("paired samples must cover the same questions in the same order")
    diff = first - second
    means = _draws(diff, clusters, draws)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    below, above = int((means <= 0).sum()), int((means >= 0).sum())
    p = 2 * min((below + 1) / (draws + 1), (above + 1) / (draws + 1))
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high),
            "p": min(1.0, p)}


def cluster_interval(values: list[float], clusters: list[str], draws: int = DRAWS,
                     level: float = 0.95) -> Interval:
    """The mean and its family-clustered percentile interval."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        nan = float("nan")
        return Interval(nan, nan, nan, "none")
    means = _draws(data, clusters, draws)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return Interval(float(data.mean()), float(low), float(high), "cluster")

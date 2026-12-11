"""Uncertainty for the reported numbers: intervals over questions.

Questions are the unit that is resampled, because the questions are the sample
from which a method's quality on this kind of corpus is estimated. Two methods
are compared on the same resampled questions (a paired bootstrap), which removes
the part of the noise that comes from some questions being harder than others.

A percentile bootstrap cannot reach beyond the values it resamples, so a group in
which every question scores 0 (or 1) would get the interval [0, 0] (or [1, 1])
whatever its size, and one fractional score among the zeros would bring that
collapse back. Every reported metric is bounded in [0, 1], so its mean gets the
Wilson score interval with the sum of the scores as successes. A score in [0, 1]
with mean p has a variance of at most p(1 - p), the variance of a 0/1 score, so
this is conservative for fractional scores, and it depends only on the mean and
the number of questions: the method is fixed by the metric, not by which values
happened to occur. Data outside [0, 1] keeps the bootstrap; `Interval.method`
says which one a cell got.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

import numpy as np

SEED = 20261209
DRAWS = 10_000


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    method: str  # "wilson", "bootstrap", or "none" for an empty sample


def z_of(level: float) -> float:
    """Two-sided normal quantile: 1.959964 at the 95% level."""
    return NormalDist().inv_cdf(1 - (1 - level) / 2)


def wilson(successes: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion. It stays inside [0, 1] and keeps a
    width of about z^2 / n at 0 of n or n of n, where a bootstrap has none.
    `successes` may be fractional: the sum of scores in [0, 1]."""
    z = z_of(level)
    share = successes / n
    centre = share + z * z / (2 * n)
    half = z * sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    low = 0.0 if successes == 0 else max(0.0, (centre - half) / scale)
    high = 1.0 if successes == n else min(1.0, (centre + half) / scale)
    return low, high


def bootstrap(data: np.ndarray, draws: int = DRAWS, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap of the mean, seeded so that every run gives the same cells."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, data.size, size=(draws, data.size))
    means = data[picks].mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(low), float(high)


def interval(values: list[float], draws: int = DRAWS, level: float = 0.95,
             bounded: bool | None = None) -> Interval:
    """Mean with a Wilson interval for a metric bounded in [0, 1], else a bootstrap one.

    `bounded=None` treats the data as bounded when every value lies in [0, 1], which
    holds for every metric the summaries report; True insists on it and False forces
    the bootstrap, for a caller whose metric is unbounded but happens to fit."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        nan = float("nan")
        return Interval(nan, nan, nan, "none")
    mean = float(data.mean())
    in_unit = bool(((data >= 0.0) & (data <= 1.0)).all())
    if bounded and not in_unit:
        raise ValueError("a bounded metric must have every value in [0, 1]")
    if in_unit and bounded is not False:
        low, high = wilson(float(data.sum()), int(data.size), level)
        return Interval(mean, low, high, "wilson")
    low, high = bootstrap(data, draws, level)
    return Interval(mean, low, high, "bootstrap")


def mean_ci(values: list[float], draws: int = DRAWS, level: float = 0.95) -> tuple[float, float,
                                                                                 float]:
    """Mean, low and high of `interval`, for callers that do not report the method."""
    cell = interval(values, draws, level)
    return cell.mean, cell.low, cell.high


def paired_diff(a: list[float], b: list[float], draws: int = DRAWS,
                level: float = 0.95) -> dict[str, float]:
    """Mean of a - b over the same questions, its interval, and a two-sided bootstrap
    p-value. Each tail counts the observed sample as one more draw, so p is at least
    2 / (draws + 1) and never reads as certainty that 10,000 draws cannot give."""
    first, second = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if first.shape != second.shape:
        raise ValueError("paired samples must cover the same questions in the same order")
    diff = first - second
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, diff.size, size=(draws, diff.size))
    means = diff[picks].mean(axis=1)
    low, high = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    below, above = int((means <= 0).sum()), int((means >= 0).sum())
    p = 2 * min((below + 1) / (draws + 1), (above + 1) / (draws + 1))
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high),
            "p": min(1.0, p)}


def percentile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q)) if values else float("nan")

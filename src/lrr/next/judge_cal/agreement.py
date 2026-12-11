"""The statistics of the calibration: Cohen's kappa, and intervals that resample
questions.

A question is the unit that is resampled everywhere, as in lrr.stats: several arms'
answers to one question, and identical texts shown once and counted for every answer
behind them, are one person decision counted several times, so they go into a draw
together. Every bootstrap here draws its picks as lrr.stats.bootstrap does, from
`np.random.default_rng(SEED)`, so two statistics computed on the same questions use
the same draws.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np

from lrr import stats

from .settings import DRAWS, SEED

UNDEFINED = 1e-12  # kappa is undefined when chance agreement is this close to 1


def confusion(person: Sequence[int], rater: Sequence[int], k: int,
              weights: Sequence[float] | None = None) -> np.ndarray:
    """k by k counts, person by row and rater by column; weighted counts when given."""
    table = np.zeros((k, k))
    w = np.ones(len(person)) if weights is None else np.asarray(weights, dtype=float)
    np.add.at(table, (np.asarray(person, dtype=int), np.asarray(rater, dtype=int)), w)
    return table


def _agreement_weights(k: int, weighted: bool) -> np.ndarray:
    """Identity for plain kappa; 1 - |i - j| / (k - 1) for linearly weighted kappa."""
    if not weighted:
        return np.eye(k)
    index = np.arange(k)
    return 1 - np.abs(index[:, None] - index[None, :]) / (k - 1)


def _kappas(tables: np.ndarray, weighted: bool) -> np.ndarray:
    """Kappa of each k by k table in a stack; NaN where it is undefined."""
    k = tables.shape[-1]
    w = _agreement_weights(k, weighted)
    total = tables.sum(axis=(-2, -1))
    safe = np.where(total > 0, total, 1.0)
    rows, cols = tables.sum(axis=-1), tables.sum(axis=-2)
    observed = (tables * w).sum(axis=(-2, -1)) / safe
    chance = np.einsum("...i,ij,...j->...", rows, w, cols) / safe**2
    undefined = (total <= 0) | (chance >= 1 - UNDEFINED)
    denominator = np.where(undefined, 1.0, 1 - chance)
    return np.where(undefined, np.nan, (observed - chance) / denominator)


def kappa(table: np.ndarray, weighted: bool = False) -> float | None:
    value = float(_kappas(np.asarray(table, dtype=float)[None], weighted)[0])
    return None if np.isnan(value) else value


def arm_weights(arms: Sequence[str]) -> list[float]:
    """Each answer's weight, so that every arm sums to 1 / (number of arms)."""
    sizes = {arm: arms.count(arm) for arm in set(arms)}
    return [1 / (len(sizes) * sizes[arm]) for arm in arms]


def _index(clusters: Sequence[Hashable]) -> tuple[np.ndarray, int]:
    """Clusters as 0 to Q - 1 in sorted order."""
    labels = sorted(set(clusters))  # type: ignore[type-var]
    position = {label: i for i, label in enumerate(labels)}
    return np.array([position[c] for c in clusters], dtype=int), len(labels)


def question_values(clusters: Sequence[Hashable], values: Sequence[float],
                    weights: Sequence[float] | None = None) -> list[float]:
    """Per question, in sorted order: the mean of its answers' values; with weights,
    Q times the question's share of the weighted sum, so the mean over questions is
    the weighted mean and lrr.stats.paired_diff applies unchanged."""
    index, nq = _index(clusters)
    x = np.asarray(values, dtype=float)
    if weights is None:
        sums = np.bincount(index, weights=x, minlength=nq)
        return (sums / np.bincount(index, minlength=nq)).tolist()
    w = np.asarray(weights, dtype=float)
    return (nq * np.bincount(index, weights=w * x, minlength=nq) / w.sum()).tolist()


def _draw_counts(nq: int, draws: int) -> np.ndarray:
    """How often each question is picked in each draw, from lrr.stats' picks."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, nq, size=(draws, nq))
    counts = np.zeros((draws, nq))
    np.add.at(counts, (np.repeat(np.arange(draws), nq), picks.ravel()), 1)
    return counts


def _quantiles(kept: np.ndarray, level: float) -> tuple[float, float]:
    low, high = np.quantile(kept, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(low), float(high)


def _draw_kappas(clusters: Sequence[Hashable], person: Sequence[int], rater: Sequence[int],
                 k: int, weights: Sequence[float] | None, weighted: bool,
                 draws: int) -> np.ndarray:
    index, nq = _index(clusters)
    w = np.ones(len(person)) if weights is None else np.asarray(weights, dtype=float)
    per_question = np.zeros((nq, k * k))
    cells = np.asarray(person, dtype=int) * k + np.asarray(rater, dtype=int)
    np.add.at(per_question, (index, cells), w)
    tables = (_draw_counts(nq, draws) @ per_question).reshape(draws, k, k)
    return _kappas(tables, weighted)


def cluster_kappa(clusters: Sequence[Hashable], person: Sequence[int], rater: Sequence[int],
                  k: int, weights: Sequence[float] | None = None, weighted: bool = False,
                  draws: int = DRAWS, level: float = 0.95
                  ) -> tuple[float | None, float | None, int]:
    """Percentile interval of kappa over resampled questions, and how many draws had
    no kappa (every resampled answer on one label for both) and were dropped."""
    values = _draw_kappas(clusters, person, rater, k, weights, weighted, draws)
    kept = values[~np.isnan(values)]
    if kept.size == 0:
        return None, None, draws
    low, high = _quantiles(kept, level)
    return low, high, int(draws - kept.size)


def cluster_ratio(clusters: Sequence[Hashable], numerators: Sequence[float],
                  denominators: Sequence[float], draws: int = DRAWS,
                  level: float = 0.95) -> tuple[float, float, float, int]:
    """sum(numerators) / sum(denominators), with a percentile interval over resampled
    questions; draws whose denominator is 0 are dropped and counted."""
    index, nq = _index(clusters)
    n = np.bincount(index, weights=np.asarray(numerators, dtype=float), minlength=nq)
    d = np.bincount(index, weights=np.asarray(denominators, dtype=float), minlength=nq)
    counts = _draw_counts(nq, draws)
    top, bottom = counts @ n, counts @ d
    keep = bottom > 0
    low, high = _quantiles(top[keep] / bottom[keep], level)
    return float(n.sum() / d.sum()), low, high, int((~keep).sum())


def paired_kappa_diff(clusters: Sequence[Hashable], person: Sequence[int],
                      rater_a: Sequence[int], rater_b: Sequence[int], k: int,
                      draws: int = DRAWS, level: float = 0.95) -> dict:
    """Kappa of rater a minus kappa of rater b against the same person labels, on the
    same resampled questions; p as in lrr.stats.paired_diff, over the kept draws."""
    a = kappa(confusion(person, rater_a, k))
    b = kappa(confusion(person, rater_b, k))
    first = _draw_kappas(clusters, person, rater_a, k, None, False, draws)
    second = _draw_kappas(clusters, person, rater_b, k, None, False, draws)
    keep = ~(np.isnan(first) | np.isnan(second))
    diff = first[keep] - second[keep]
    value = None if a is None or b is None else a - b
    if diff.size == 0:
        return {"value": value, "low": None, "high": None, "p": None,
                "undefined_draws": draws}
    low, high = _quantiles(diff, level)
    below, above = int((diff <= 0).sum()), int((diff >= 0).sum())
    p = 2 * min((below + 1) / (diff.size + 1), (above + 1) / (diff.size + 1))
    return {"value": value, "low": low, "high": high, "p": min(1.0, p),
            "undefined_draws": int(draws - diff.size)}


def lean(clusters: Sequence[Hashable], person_yes: Sequence[bool], rater_yes: Sequence[bool],
         weights: Sequence[float] | None = None) -> dict:
    """Which way a rater errs against the person: the counts of answers it called
    correct and the person did not (lenient) and the reverse (strict), described; and
    the tested gap, rater yes rate minus person yes rate, paired over questions."""
    rater = [float(r) for r in rater_yes]
    person = [float(p) for p in person_yes]
    a, b = question_values(clusters, rater, weights), question_values(clusters, person, weights)
    diff = stats.paired_diff(a, b)
    return {"lenient": sum(r and not p for r, p in zip(rater_yes, person_yes, strict=True)),
            "strict": sum(p and not r for r, p in zip(rater_yes, person_yes, strict=True)),
            "person_yes": float(np.mean(b)), "rater_yes": float(np.mean(a)),
            "lean": diff["diff"], "lean_low": diff["low"], "lean_high": diff["high"],
            "lean_p": diff["p"]}


def sides_with_judge(clusters: Sequence[Hashable], person: Sequence[bool],
                     judge: Sequence[bool], exact: Sequence[bool],
                     weights: Sequence[float] | None = None) -> dict:
    """Among answers where the judge and exact match disagree, the share where the
    person's verdict is the judge's. A Wilson interval over the questions that hold
    such an answer; with weights, the question bootstrap of the weighted share."""
    rows = [i for i in range(len(person)) if judge[i] != exact[i]]
    picked = [clusters[i] for i in rows]
    sided = [float(person[i] == judge[i]) for i in rows]
    out = {"n": len(rows), "questions": len(set(picked))}
    if not rows:
        return out | {"value": None, "low": None, "high": None}
    if weights is None:
        cell = stats.interval(question_values(picked, sided))
        return out | {"value": cell.mean, "low": cell.low, "high": cell.high}
    w = [weights[i] for i in rows]
    value, low, high, _ = cluster_ratio(picked, [x * y for x, y in zip(w, sided, strict=True)],
                                        w)
    return out | {"value": value, "low": low, "high": high}

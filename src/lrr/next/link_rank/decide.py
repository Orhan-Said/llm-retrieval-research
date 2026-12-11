"""The decision rules, stated before the run.

Rule 1, alias raised: on 13 questions the percentile bootstrap is too generous (4 of 4
questions up gives a low above 0 and p 0.015, where the exact sign test gives 0.125), so
a variant raises alias recall@5 on one size only when the interval low is above 0 and
the exact two-sided sign test on the questions ahead and behind is below `ALPHA`.

Rule 2, the other 147 questions: `worse` when the interval high is below 0, else
`not worse` when the low is at or above `HARM_MARGIN`, else `inconclusive`. A null
simulation with the row's own churn says how often a method with no effect would
miss `not worse`; it is descriptive and changes no class.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from lrr.next.common import sign_p
from lrr.next.link_rank.settings import ALPHA, HARM_MARGIN
from lrr.stats import paired_diff

__all__ = ["alias_raised", "guard_class", "null_inconclusive", "sign_p"]


def alias_raised(pair: Mapping) -> bool:
    return bool(pair["low"] > 0 and sign_p(pair["ahead"], pair["behind"]) < ALPHA)


def guard_class(pair: Mapping, margin: float = HARM_MARGIN) -> str:
    if pair["high"] < 0:
        return "worse"
    if pair["low"] >= margin:
        return "not worse"
    return "inconclusive"


def null_inconclusive(magnitudes: Sequence[float], n: int, margin: float, reps: int,
                      seed: int) -> float:
    """Share of `reps` methods with no effect and this row's churn that would not be
    classed `not worse`: each replicate gives the row's non-zero absolute differences
    fair random signs, pads them with zeros to `n` questions and runs `paired_diff`."""
    if len(magnitudes) > n or reps < 1:
        raise ValueError(f"{len(magnitudes)} differing questions among {n}, {reps} replicates")
    rng = np.random.default_rng(seed)
    padding = [0.0] * (n - len(magnitudes))
    zeros = [0.0] * n
    missed = 0
    for _ in range(reps):
        signs = rng.choice([-1.0, 1.0], size=len(magnitudes))
        diffs = [float(s * m) for s, m in zip(signs, magnitudes, strict=True)] + padding
        if guard_class(paired_diff(diffs, zeros), margin) != "not worse":
            missed += 1
    return missed / reps

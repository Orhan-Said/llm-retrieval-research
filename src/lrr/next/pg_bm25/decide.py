"""The decision rules of the follow-up, fixed in the design before the run.

Each rule reads an interval the report prints, so a reader can check a decision
against the table: equivalence and non-inferiority against `MARGIN`, a reading of
ahead, behind or level, and an unpaired bootstrap for the difference between two
subgroups' paired differences.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from lrr.next.pg_bm25.settings import ALPHA, INTERACTION_DRAWS, INTERACTION_SEED, LEVEL

Reading = Literal["ahead", "behind", "level"]


def reading(low: float, high: float) -> Reading:
    """Ahead when the whole interval is above zero, behind when below, else level."""
    if low > 0:
        return "ahead"
    if high < 0:
        return "behind"
    return "level"


def equivalent(low: float, high: float, margin: float) -> bool:
    """The interval lies inside [-margin, margin]."""
    return -margin <= low and high <= margin


def noninferior(low: float, margin: float) -> bool:
    """The interval's low end is above -margin."""
    return low > -margin


def decision_level(claims: int) -> float:
    """Two-sided level of a Bonferroni interval over `claims` claims, rounded so that
    0.975 reads as 0.975 and not as its binary neighbour."""
    return round(1 - ALPHA / claims, 10)


def share(diff: float, gap: float) -> float:
    """The part of a gap that a difference accounts for."""
    return diff / gap


def interaction(diff_a: Sequence[float], diff_b: Sequence[float]) -> tuple[float, float, float]:
    """Mean of group a minus mean of group b, with a percentile bootstrap interval at
    `LEVEL` in which each group is resampled on its own (the groups hold different
    questions, so no pairing exists)."""
    a, b = np.asarray(diff_a, dtype=float), np.asarray(diff_b, dtype=float)
    rng = np.random.default_rng(INTERACTION_SEED)
    means_a = a[rng.integers(0, a.size, size=(INTERACTION_DRAWS, a.size))].mean(axis=1)
    means_b = b[rng.integers(0, b.size, size=(INTERACTION_DRAWS, b.size))].mean(axis=1)
    low, high = np.quantile(means_a - means_b, [(1 - LEVEL) / 2, 1 - (1 - LEVEL) / 2])
    return float(a.mean() - b.mean()), float(low), float(high)

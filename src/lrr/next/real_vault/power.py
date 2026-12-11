"""What thirty questions can show, computed from the published synthetic rows only.

A paired interval excludes zero only with enough one-sided wins, so there is a floor
below which no difference is measurable whatever its size; above it, the detectable
size at 80% power follows from the spread of the published per-question differences,
reweighted to this follow-up's question mix. The report's `mde80` comes from this
table, never from the real-vault rows, so it cannot be tuned on them.
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from lrr import stats
from lrr.next.common import published
from lrr.next.real_vault.settings import (
    DRAW_SEED,
    EMBEDDER,
    MAPPING,
    PLAN,
    POWER_N,
    PRIMARY_PAIRS,
    SENSITIVITY,
    SIM_DRAWS,
    SIMS,
    Z_SUM,
)

SOURCES = ("vault-S", "vault-L", "vault-XL")
METRIC = "recall@5"


def floor_count(n: int) -> int:
    """The fewest one-sided differing questions (the rest tied) whose paired bootstrap
    interval lies strictly above zero."""
    for wins in range(1, n + 1):
        if stats.paired_diff([1.0] * wins + [0.0] * (n - wins), [0.0] * n)["low"] > 0:
            return wins
    raise ValueError(f"no number of wins of {n} gives an interval above zero")


def floor_diff(n: int) -> float:
    return floor_count(n) / n


def mde(sd: float, n: int) -> float:
    """Detectable mean difference at 80% power and a two-sided 5% level."""
    return Z_SUM * sd / sqrt(n)


def mde80(floor: float, size: float) -> float:
    """The value the report uses: no difference below the floor is measurable."""
    return max(floor, size)


def stratified_gap(diffs: dict[str, list[float]], plan: dict[str, int]) -> float:
    total = sum(plan.values())
    return sum(plan[f] / total * float(np.mean(diffs[f])) for f in plan)


def stratified_sd(diffs: dict[str, list[float]], plan: dict[str, int]) -> float:
    """Per-question sd whose standard error over the planned mix equals that of the
    stratified mean: sqrt of the weighted within-family variances (ddof 1)."""
    total = sum(plan.values())
    return sqrt(sum(plan[f] / total * float(np.var(diffs[f], ddof=1)) for f in plan))


def simulated_power(diffs: dict[str, list[float]], plan: dict[str, int], sims: int,
                    draws: int, seed: int) -> float:
    """Share of simulated question sets, resampled within family in the planned counts,
    whose paired interval lies on the side of the stratified gap."""
    gap = stratified_gap(diffs, plan)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(sims):
        sample = np.concatenate([rng.choice(np.asarray(diffs[f], dtype=float), size=plan[f])
                                 for f in plan])
        cell = stats.paired_diff(list(sample), [0.0] * len(sample), draws)
        hits += (gap > 0 and cell["low"] > 0) or (gap < 0 and cell["high"] < 0)
    return hits / sims


def family_counts(mapping: str, counts: dict[str, int]) -> dict[str, int]:
    """Questions per synthetic family from questions per subtype, with link/hop read as
    `mapping`, in plan order."""
    return {(mapping if subtype in SENSITIVITY else MAPPING[subtype]): counts.get(subtype, 0)
            for _, subtype, _, _ in PLAN}


def plan_counts(mapping: str, n: int) -> dict[str, int]:
    """Questions per synthetic family for a set of n, with link/hop read as `mapping`."""
    base = sum(count for _, _, count, _ in PLAN)
    return family_counts(mapping, {subtype: count * n // base
                                   for _, subtype, count, _ in PLAN})


def synthetic_family(row: dict) -> str:
    """The family of a published vault question: its type, or for link-following the
    first part of its subtype (backlink, opaque, alias)."""
    if row["type"] == "link-following":
        return row["subtype"].split("/")[0]
    return row["type"]


def published_diffs(source: str, method: str, baseline: str) -> dict[str, list[float]]:
    mine, theirs = published(source, method, EMBEDDER), published(source, baseline, EMBEDDER)
    if [r["id"] for r in mine] != [r["id"] for r in theirs]:
        raise ValueError(f"{source}: {method} and {baseline} rows cover different questions")
    diffs: dict[str, list[float]] = {}
    for a, b in zip(mine, theirs, strict=True):
        diffs.setdefault(synthetic_family(a), []).append(a[METRIC] - b[METRIC])
    return diffs


def power_rows(sources: tuple[str, ...] = SOURCES, sims: int = SIMS,
               draws: int = SIM_DRAWS, realized: dict[str, int] | None = None) -> list[dict]:
    """The power table: each primary pair, synthetic source, mapping and set size. The
    planned sizes come first (counts "plan"); with `realized`, the questions per
    subtype of the v2 file, one more row per mapping at those counts (counts "v2"), so
    that a shortfall reads its floor and detectable size at the size it has. Either
    way the spread comes from the published rows only."""
    rows = []
    for method, baseline in PRIMARY_PAIRS:
        for source in sources:
            diffs = published_diffs(source, method, baseline)
            for mapping in ("multi-hop", *SENSITIVITY.values()):
                sets = [("plan", plan_counts(mapping, n)) for n in POWER_N]
                if realized is not None:
                    sets.append(("v2", family_counts(mapping, realized)))
                for counts, plan in sets:
                    n = sum(plan.values())
                    sd = stratified_sd(diffs, plan)
                    size = mde(sd, n)
                    floor = floor_diff(n)
                    rows.append({
                        "pair": f"{method} vs {baseline}", "method": method,
                        "baseline": baseline, "metric": METRIC, "source": source,
                        "mapping": mapping, "counts": counts, "n": n,
                        "mix": " ".join(f"{f}={c}" for f, c in plan.items()),
                        "gap": stratified_gap(diffs, plan),
                        "sd": sd, "mde": size, "floor_count": floor_count(n),
                        "floor_diff": floor, "mde80": mde80(floor, size),
                        "power": simulated_power(diffs, plan, sims, draws, DRAW_SEED),
                        "sims": sims, "draws": draws, "seed": DRAW_SEED})
    return rows

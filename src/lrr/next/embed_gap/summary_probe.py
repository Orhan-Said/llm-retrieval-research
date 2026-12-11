"""Probe tables: recall per kind with the range over builds, and the paired tests.

Every number is computed from the per-query recall the probe rows keep, so a table
can be rebuilt without asking a store again. A kind's recall is the mean over builds
of the build means; the range is the lowest and highest build. Twin strata and the
contrast-matched pairs come from the geometry rows of the same queries.

A pgvector setting whose plan was not an index scan searched exactly, so every
comparison on it is 0 by construction. Its pair rows keep the numbers with
`plan_is_index` False, but get no verdict and leave every family ("excluded").
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from lrr.next.embed_gap.inference import (
    build_permutation,
    matched_pairs,
    two_level,
    verdict,
)
from lrr.next.embed_gap.settings import MIN_PAIRS, PERTURB_GRID, PRIMARY_PERTURB, PRIMARY_STORE

EXCLUDED = "excluded"  # the family of a comparison on a sequential scan
MAIN_CORPUS = "vault-XL"  # the families are stated for the published probe's size
POOL = "held-out~pool"  # every perturbed held-out query, at every value of the grid
HP = f"held-out~{PRIMARY_PERTURB}"
# (comparison, kind a, kind b, family at the primary store) asked on the same P0 builds.
SAME_BUILDS = (("Q0 vs QI", "questions/Q0", "questions/QI", "primary"),
               ("QS vs QI", "questions/QS", "questions/QI", "mechanism"),
               ("HP1.0 vs H", HP, "held-out", "mechanism"),
               ("HO vs H", "held-out+offset", "held-out", "exploratory"),
               *((f"HP{a} vs H", f"held-out~{a}", "held-out", "exploratory")
                 for a in PERTURB_GRID if a != PRIMARY_PERTURB))
# (comparison, kind a, family): kind a against the perturbed pool, matched on rc10.
MATCHED = (("QI vs HP, matched", "questions/QI", "equivalence"),
           ("QS vs HP, matched", "questions/QS", "equivalence"),
           ("HO vs HP, matched", "held-out+offset", "mechanism"))
# Kinds asked on both passage variants; PH against P0 on different builds.
BOTH_VARIANTS = (("questions/QI", "primary"), ("questions/Q0", "exploratory"),
                 ("held-out", "exploratory"), ("in-index", "exploratory"))

Key = tuple[str, str, str, str, str]  # corpus, store, setting, passage variant, kind


def by_kind(rows: Sequence[dict]) -> dict[Key, list[dict]]:
    """Probe rows grouped by corpus, store, setting, passage variant and kind, each
    group ordered by build."""
    groups: dict[Key, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["corpus"], row["store"], row["variant"], row["passage_variant"],
                row["queries"])].append(row)
    return {key: sorted(group, key=lambda r: r["build"]) for key, group in groups.items()}


def matrix(group: Sequence[dict]) -> np.ndarray:
    """Per-query recall, one row per build."""
    return np.array([r["per_query"] for r in group], dtype=np.float64)


def plan_is_index(group: Sequence[dict]) -> bool | None:
    """Whether every build's plan for the setting was an index scan; None for a
    store that records no plan. A sequential scan is exact and leaves the comparison."""
    plans = [r.get("plan") for r in group]
    if all(plan is None for plan in plans):
        return None
    return all(plan is not None and "Index Scan" in " ".join(plan) for plan in plans)


def _summary(group: Sequence[dict], columns: np.ndarray | None) -> dict:
    values = matrix(group) if columns is None else matrix(group)[:, columns]
    means = values.mean(axis=1)
    evidence = [float(r["evidence_recall@10"]) for r in group if "evidence_recall@10" in r]
    exact = [float(r["evidence_recall@10_exact"]) for r in group
             if "evidence_recall@10_exact" in r]
    whole = columns is None and len(evidence) == len(group) == len(exact)
    return {"builds": len(group), "n": values.shape[1], "recall@10": float(means.mean()),
            "recall@10_min": float(means.min()), "recall@10_max": float(means.max()),
            "queries_with_full_recall": float((values == 1.0).sum(axis=1).mean()),
            "evidence_recall@10": float(np.mean(evidence)) if whole else None,
            "evidence_recall@10_exact": float(np.mean(exact)) if whole else None,
            "errors": int(sum(r["errors"] for r in group))}


def probe_table(rows: Sequence[dict], twins: Mapping[tuple[str, str, str], Sequence[bool]]
                ) -> list[dict]:
    """One row per kind and setting over all its queries, and for a chunk kind with
    twin flags one row each for the queries with and without a near-twin."""
    out = []
    for (corpus, store, setting, passage, kind), group in by_kind(rows).items():
        first = group[0]
        fixed = {"corpus": corpus, "store": store, "setting": setting,
                 "passage_variant": passage, "queries": kind,
                 "query_variant": first.get("query_variant"), "perturb": first.get("perturb")}
        tail = {"segments_seen": " ".join(sorted({str(r.get("segments")) for r in group})),
                "plan_is_index": plan_is_index(group)}
        out.append({**fixed, "twin": "all", **_summary(group, None), **tail})
        flags = twins.get((corpus, passage, kind))
        if flags is None:
            continue
        flags_array = np.asarray(flags, dtype=bool)
        for label, chosen in (("yes", flags_array), ("no", ~flags_array)):
            if chosen.any():
                out.append({**fixed, "twin": label, **_summary(group, np.flatnonzero(chosen)),
                            **tail})
    return out


def _tested(store: str, setting: str, corpus: str, family: str) -> str:
    primary = (store, setting) == PRIMARY_STORE and corpus == MAIN_CORPUS
    return family if primary else "exploratory"


def same_build_pairs(groups: Mapping[Key, list[dict]], corpus: str, store: str,
                     setting: str) -> list[dict]:
    out = []
    for comparison, kind_a, kind_b, family in SAME_BUILDS:
        a = groups.get((corpus, store, setting, "P0", kind_a))
        b = groups.get((corpus, store, setting, "P0", kind_b))
        if a is None or b is None:
            continue
        test = two_level(matrix(a), matrix(b), paired_builds=True)
        out.append({"comparison": comparison, "kind_a": kind_a, "kind_b": kind_b,
                    "passage_a": "P0", "passage_b": "P0", "design": "same_builds",
                    "n": len(a[0]["per_query"]), **test, "p_method": "two_level_bootstrap",
                    "family": _tested(store, setting, corpus, family), "separated": None,
                    "plan_is_index": plan_is_index([*a, *b])})
    return out


def variant_pairs(groups: Mapping[Key, list[dict]], corpus: str, store: str,
                  setting: str) -> list[dict]:
    out = []
    for kind, family in BOTH_VARIANTS:
        a = groups.get((corpus, store, setting, "PH", kind))
        b = groups.get((corpus, store, setting, "P0", kind))
        if a is None or b is None:
            continue
        ma, mb = matrix(a), matrix(b)
        test = two_level(ma, mb, paired_builds=False)
        a_means, b_means = ma.mean(axis=1), mb.mean(axis=1)
        separated = bool(a_means.min() > b_means.max() or a_means.max() < b_means.min())
        permuted = build_permutation(a_means.tolist(), b_means.tolist())
        out.append({"comparison": f"PH vs P0, {kind}", "kind_a": kind, "kind_b": kind,
                    "passage_a": "PH", "passage_b": "P0", "design": "different_builds",
                    "n": ma.shape[1], **test, "p": permuted, "p_method": "build_permutation",
                    "family": _tested(store, setting, corpus, family), "separated": separated,
                    "plan_is_index": plan_is_index([*a, *b])})
    return out


def pool_of(groups: Mapping[Key, list[dict]], rc: Mapping[tuple[str, str, str], list[float]],
            corpus: str, store: str, setting: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-query recall and rc10 of every perturbed held-out query, side by side."""
    kinds = [f"held-out~{a}" for a in PERTURB_GRID]
    found = [groups.get((corpus, store, setting, "P0", k)) for k in kinds]
    if any(g is None for g in found) or any((corpus, "P0", k) not in rc for k in kinds):
        return None
    recalls = np.concatenate([matrix(g) for g in found if g is not None], axis=1)
    return recalls, np.concatenate([rc[(corpus, "P0", k)] for k in kinds])


def matched_rows(groups: Mapping[Key, list[dict]], rc: Mapping[tuple[str, str, str], list[float]],
                 corpus: str, store: str, setting: str) -> list[dict]:
    pool = pool_of(groups, rc, corpus, store, setting)
    pool_rows = [r for a in PERTURB_GRID
                 for r in groups.get((corpus, store, setting, "P0", f"held-out~{a}"), [])]
    out = []
    for comparison, kind, family in MATCHED:
        a = groups.get((corpus, store, setting, "P0", kind))
        if pool is None or a is None or (corpus, "P0", kind) not in rc:
            continue
        pairs = matched_pairs(np.asarray(rc[(corpus, "P0", kind)]), pool[1])
        row = {"comparison": comparison, "kind_a": kind, "kind_b": POOL, "passage_a": "P0",
               "passage_b": "P0", "design": "matched", "n": len(pairs),
               "family": _tested(store, setting, corpus, family), "separated": None,
               "testable": len(pairs) >= MIN_PAIRS,
               "plan_is_index": plan_is_index([*a, *pool_rows])}
        if row["testable"]:
            rows_a = [i for i, _ in pairs]
            rows_b = [j for _, j in pairs]
            test = two_level(matrix(a)[:, rows_a], pool[0][:, rows_b], paired_builds=True)
            equivalence = family == "equivalence"
            row = {**row, **test, "p": None if equivalence else test["p"],
                   "p_method": None if equivalence else "two_level_bootstrap"}
        out.append(row)
    return out


def probe_pairs(rows: Sequence[dict], rc: Mapping[tuple[str, str, str], list[float]]
                ) -> list[dict]:
    """Every pre-named comparison on every corpus, store and setting, with its verdict.
    Families are named here; Holm is applied with the retrieval family in summary.py."""
    groups = by_kind(rows)
    settings = sorted({(c, s, v) for c, s, v, _, _ in groups})
    out = []
    for corpus, store, setting in settings:
        found = [*same_build_pairs(groups, corpus, store, setting),
                 *variant_pairs(groups, corpus, store, setting),
                 *matched_rows(groups, rc, corpus, store, setting)]
        for row in found:
            if row["plan_is_index"] is False:
                judged: dict = {"direction": None, "within_margin": None, "family": EXCLUDED}
            else:
                judged = verdict(row["low"], row["high"]) if "low" in row else {}
            out.append({"corpus": corpus, "store": store, "setting": setting, **row, **judged})
    return out

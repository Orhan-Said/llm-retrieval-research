"""Whether the lead of one method over another changed between two conditions.

retrieval_pairs.csv says that a method leads another under one condition, and
retrieval_conditions.csv says what a condition costs each method on its own. Neither
says whether the lead itself grew or shrank on the larger vault or with the smaller
model, and two leads read side by side cannot say it either, because each carries its
own noise. A contrast pairs the leads question by question: for each question the
lead under the condition minus the lead under the base condition, so all four files
must hold the same questions. Pool metrics are not contrasted.
"""

from __future__ import annotations

from collections import defaultdict

from lrr.stats import paired_diff
from lrr.summary import (
    CONDITIONS,
    DECIMALS,
    PAIR_METRICS,
    Condition,
    kinds_of,
    missing_of,
    pairs_for,
)
from lrr.summary_checks import Runs, made_by, same_settings

# Every condition of retrieval_conditions.csv, and the largest vault against the large
# one, so that a lead that grows with the vault can be followed past vault-L. The extra
# entry stays out of CONDITIONS, whose table keeps its rows.
CONTRASTS: tuple[tuple[Condition, Condition], ...] = (
    *CONDITIONS,
    (("vault-XL", "bge-base"), ("vault-L", "bge-base")),
)
# A lead is a difference of two floats, so two equal leads can differ in the last bit
# (0.7 - 0.2 against 0.6 - 0.1). Leads closer than this are counted as equal.
TIE = 1e-9


def by_condition(runs: Runs) -> dict[Condition, dict[str, list[dict]]]:
    """The rows of each method, by corpus and embedder."""
    out: dict[Condition, dict[str, list[dict]]] = defaultdict(dict)
    for (corpus, embedder, method), rows in runs.items():
        out[corpus, embedder][method] = rows
    return out


def file_name(condition: Condition, method: str) -> str:
    corpus, embedder = condition
    return f"{corpus}__{method}__{embedder}.jsonl"


def same_ids(files: dict[str, list[dict]], method: str, baseline: str) -> None:
    """The four files are paired question by question, so they must hold the same
    question ids in the same order."""
    ids = {tuple(r["id"] for r in rows) for rows in files.values()}
    if len(ids) > 1:
        raise ValueError(f"{', '.join(files)}: not the same questions in the same order, so "
                         f"the lead of {method} over {baseline} cannot be paired")


def differing_leads(now: list[float], then: list[float]) -> int:
    """Questions on which the lead differs between the two conditions."""
    return sum(abs(a - b) > TIE for a, b in zip(now, then, strict=True))


def lead(rows: list[dict], base: list[dict], keep: list[int], metric: str) -> list[float]:
    return [rows[i][metric] - base[i][metric] for i in keep]


def contrast(now: Condition, then: Condition, method: str, baseline: str,
             files: dict[str, list[dict]], skip: set[str]) -> list[dict]:
    """The rows of one pair under two conditions: all questions, each kind, each metric."""
    mine, theirs, mine_then, theirs_then = files.values()
    kinds = ["all", *dict.fromkeys(k for r in mine for k in kinds_of(r))]
    head = {"method": method, "baseline": baseline, "corpus": now[0], "embedder": now[1],
            "base_corpus": then[0], "base_embedder": then[1]}
    out = []
    for kind in kinds:
        keep = [i for i, r in enumerate(mine) if kind == "all" or kind in kinds_of(r)]
        for metric in (m for m in PAIR_METRICS if m not in skip):
            lead_now = lead(mine, theirs, keep, metric)
            lead_base = lead(mine_then, theirs_then, keep, metric)
            diff = paired_diff(lead_now, lead_base)
            out.append({**head, "questions": kind, "n": len(keep), "metric": metric,
                        **{k: round(v, DECIMALS) for k, v in diff.items()},
                        "differing": differing_leads(lead_now, lead_base),
                        **made_by(*files.values())})
    return out


def contrast_pairs(runs: Runs,
                   conditions: tuple[tuple[Condition, Condition], ...] = CONTRASTS) -> list[dict]:
    """For each condition and each pair of pairs_for() with files under both, the lead
    of the method over the baseline under the condition minus its lead under the base
    condition, paired over the same questions. A pair or a condition whose files are
    not there is skipped, as in pairs_for and condition_pairs."""
    missing = missing_of(runs)
    sets = by_condition(runs)
    out = []
    for now, then in conditions:
        methods_now, methods_then = sets.get(now, {}), sets.get(then, {})
        shared = [m for m in methods_now if m in methods_then]
        for method, baseline in pairs_for(shared):
            for name in (method, baseline):
                same_settings(f"{now[0]} {now[1]} and {then[0]} {then[1]} {name}",
                              methods_now[name], methods_then[name])
            files = {file_name(now, method): methods_now[method],
                     file_name(now, baseline): methods_now[baseline],
                     file_name(then, method): methods_then[method],
                     file_name(then, baseline): methods_then[baseline]}
            same_ids(files, method, baseline)
            skip = {field for condition in (now, then) for name in (method, baseline)
                    for field in missing[(*condition, name)]}
            out += contrast(now, then, method, baseline, files, skip)
    return out

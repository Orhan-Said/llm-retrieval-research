"""The quality-side summary tables of link_rank: quality, pairs, decisions, answer ranks.

`runs` maps corpus to method to that method's rows. Every table row takes its code and
commit from `lrr.next.common.same_code` over the rows behind it, which refuses rows of
two code versions. Nothing is adjusted for multiple comparisons except the information
column `sign_p_holm` over the alias primaries; decisions use the unadjusted rules
fixed in advance (`decide.py`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import median

from lrr.next.common import holm, paired_row, same_code
from lrr.next.link_rank import decide
from lrr.next.link_rank.ranks import groups
from lrr.next.link_rank.settings import (
    ALIAS,
    CONTROL,
    EMBEDDER,
    HARM_MARGIN,
    NOT_ALIAS,
    NULL_REPS,
    SEED,
    VARIANTS,
)
from lrr.stats import interval

Runs = Mapping[str, Mapping[str, list[dict]]]
DECIMALS = 6
PAIRS = (*((m, "graph_expand") for m in ("link_context", CONTROL, "link_bonus", "link_both")),
         *((m, "hybrid_rerank") for m in ("link_context", CONTROL, "link_bonus", "link_both")),
         ("link_context", CONTROL), ("graph_expand", "hybrid_rerank"),
         ("link_both", "link_context"), ("link_both", "link_bonus"))
METRICS = ("recall@5", "complete@5", "mrr")
TWO_NOTE = ("link-following/opaque", ALIAS)
GROUPS = ("all", "factoid", "multi-hop", "cross-note", "link-following",
          "link-following/backlink", "link-following/opaque", ALIAS, NOT_ALIAS)
GUARD_TYPES = ("factoid", "multi-hop", "cross-note")
SIZES = ("vault-S", "vault-L", "vault-XL")


def role(method: str, baseline: str, group: str, metric: str) -> str:
    """Which comparisons carry claims (primary), which were named in advance as
    descriptive guard rows, and the rest."""
    variant = method in VARIANTS and baseline == "graph_expand"
    if metric == "recall@5" and (
            (variant and group in (ALIAS, NOT_ALIAS))
            or (method == "link_context" and baseline == CONTROL and group == ALIAS)):
        return "primary"
    if variant and ((metric == "complete@5" and group == NOT_ALIAS)
                    or (metric == "recall@5" and group in GUARD_TYPES)):
        return "guard"
    return "descriptive"


def rounded(row: Mapping) -> dict:
    return {k: round(v, DECIMALS) if isinstance(v, float) else v for k, v in row.items()}


def paired_values(a: Sequence[Mapping], b: Sequence[Mapping], group: str, metric: str
                  ) -> tuple[list[float], list[float], list[str]]:
    """Values of both methods on the questions of `group` they share, by id."""
    other = {r["id"]: r for r in b}
    ids = sorted(r["id"] for r in a if r["id"] in other and group in groups(r))
    mine = {r["id"]: r for r in a}
    return ([float(mine[i][metric]) for i in ids], [float(other[i][metric]) for i in ids],
            ids)


def pairs_table(runs: Runs) -> list[dict]:
    out = []
    for corpus, methods in runs.items():
        for method, baseline in PAIRS:
            if method not in methods or baseline not in methods:
                continue
            a, b = methods[method], methods[baseline]
            made = same_code(a, b)
            for group in GROUPS:
                metrics = (*METRICS, *(("answer_rr",) if group in TWO_NOTE else ()))
                for metric in metrics:
                    x, y, _ = paired_values(a, b, group, metric)
                    if not x:
                        continue
                    pair = paired_row(x, y)
                    out.append(rounded({
                        "corpus": corpus, "embedder": EMBEDDER, "method": method,
                        "baseline": baseline, "questions": group, "metric": metric,
                        "role": role(method, baseline, group, metric), **pair,
                        "sign_p": decide.sign_p(pair["ahead"], pair["behind"]), **made}))
    return out


def _alias_primary(pair: Mapping) -> bool:
    return (pair["role"] == "primary" and pair["questions"] == ALIAS
            and pair["metric"] == "recall@5")


def decisions_table(pairs: Sequence[Mapping], runs: Runs, reps: int = NULL_REPS
                    ) -> list[dict]:
    """The primaries with their outcome: alias rows by rule 1, not-alias rows by rule 2
    with the null churn share and its number of replicates, so a trial's table cannot
    pass for the full one; `raised_all_sizes` per method and baseline."""
    alias = [p for p in pairs if _alias_primary(p)]
    adjusted = holm([float(p["sign_p"]) for p in alias])
    holm_of = {(p["corpus"], p["method"], p["baseline"]): q
               for p, q in zip(alias, adjusted, strict=True)}
    raised = {(p["corpus"], p["method"], p["baseline"]) for p in alias if decide.alias_raised(p)}
    out = []
    for p in pairs:
        if p["role"] != "primary":
            continue
        key = (p["corpus"], p["method"], p["baseline"])
        common = {"corpus": p["corpus"], "method": p["method"], "baseline": p["baseline"],
                  "low": p["low"], "high": p["high"], "diff": p["diff"], "n": p["n"],
                  "ahead": p["ahead"], "behind": p["behind"], "sign_p": p["sign_p"],
                  "differing": p["differing"]}
        if _alias_primary(p):
            every = all((size, p["method"], p["baseline"]) in raised for size in SIZES)
            out.append({**common, "rule": "alias_raised",
                        "outcome": "raised" if key in raised else "not raised",
                        "sign_p_holm": round(holm_of[key], DECIMALS),
                        "holm_family": len(alias), "null_inconclusive": None,
                        "null_reps": None, "raised_all_sizes": every,
                        "code": p["code"], "commit": p["commit"]})
        else:
            null = decide.null_inconclusive(*_churn(p, runs), HARM_MARGIN, reps, SEED)
            out.append({**common, "rule": "not_alias", "outcome": decide.guard_class(p),
                        "sign_p_holm": None, "holm_family": None,
                        "null_inconclusive": round(null, DECIMALS), "null_reps": reps,
                        "raised_all_sizes": None,
                        "code": p["code"], "commit": p["commit"]})
    return out


def _churn(pair: Mapping, runs: Runs) -> tuple[list[float], int]:
    """The absolute non-zero per-question differences of a pair row, and its n."""
    methods = runs[pair["corpus"]]
    x, y, _ = paired_values(methods[pair["method"]], methods[pair["baseline"]],
                            pair["questions"], pair["metric"])
    return [abs(p - q) for p, q in zip(x, y, strict=True) if p != q], len(x)


def _rank(value: int | None) -> float:
    return float("inf") if value is None else float(value)


def answer_rank_table(runs: Runs) -> list[dict]:
    """Where the answer note of the opaque and alias questions sits, and how it moved
    against graph_expand (a note outside the pool counts as ranked last)."""
    out = []
    for corpus, methods in runs.items():
        base = {r["id"]: r for r in methods.get("graph_expand", [])}
        for method, rows in methods.items():
            for family in TWO_NOTE:
                mine = [r for r in rows if family in groups(r)]
                if not mine:
                    continue
                ranked = [r["answer_rank"] for r in mine if r["answer_rank"] is not None]
                moves = [(_rank(base[r["id"]]["answer_rank"]), _rank(r["answer_rank"]))
                         for r in mine if r["id"] in base]
                out.append({"corpus": corpus, "method": method, "family": family,
                            "n": len(mine), "answer_in_pool": len(ranked),
                            "answer_top5": sum(1 for x in ranked if x <= 5),
                            "answer_rank_median": median(ranked) if ranked else None,
                            "into_top5": sum(1 for b, a in moves if b > 5 >= a),
                            "out_of_top5": sum(1 for b, a in moves if a > 5 >= b),
                            "better": sum(1 for b, a in moves if a < b),
                            "worse": sum(1 for b, a in moves if a > b),
                            "same": sum(1 for b, a in moves if a == b),
                            **same_code(rows, list(base.values()))})
    return out


QUALITY_METRICS = ("recall@5", "complete@5", "mrr", "recall@10", "shown_recall@5",
                   "pool_recall")


def _cells(metric: str, values: list[float]) -> dict:
    cell = interval(values, bounded=True)
    return {metric: round(cell.mean, DECIMALS), f"{metric}_low": round(cell.low, DECIMALS),
            f"{metric}_high": round(cell.high, DECIMALS), f"{metric}_interval": cell.method}


def quality_table(runs: Runs) -> list[dict]:
    """Means with Wilson intervals per corpus, method and group, and for the two-note
    families where the answer note sits; what the reranker was shown, per method."""
    out = []
    for corpus, methods in runs.items():
        for method, rows in methods.items():
            made = same_code(rows)
            for group in GROUPS:
                mine = [r for r in rows if group in groups(r)]
                if not mine:
                    continue
                cells = {k: v for metric in QUALITY_METRICS
                         for k, v in _cells(metric, [float(r[metric]) for r in mine]).items()}
                ranked = [r["answer_rank"] for r in mine if r.get("answer_rank") is not None]
                two = group in TWO_NOTE
                out.append({
                    "corpus": corpus, "embedder": EMBEDDER, "method": method,
                    "questions": group, "n": len(mine), **cells,
                    "answer_in_pool": len(ranked) if two else None,
                    "answer_not_in_pool": len(mine) - len(ranked) if two else None,
                    "answer_top5": sum(1 for x in ranked if x <= 5) if two else None,
                    "answer_rank_median": median(ranked) if two and ranked else None,
                    "answer_rr": round(sum(r["answer_rr"] for r in mine) / len(mine),
                                       DECIMALS) if two else None,
                    "prefixed_chunks_median": median(r["prefixed_chunks"] for r in mine),
                    "reranker_tokens_median": median(r["reranker_tokens"] for r in mine),
                    "reranker_truncated": sum(r["reranker_truncated"] for r in mine),
                    **made})
    return out

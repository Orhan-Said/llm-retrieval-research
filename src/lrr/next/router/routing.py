"""LLM-free routing: the keyword rule, the three targets, and the routing tables.

A router sends each question to the structured path or to text retrieval, one
decision per question. It is scored against three targets, and every sentence names
its target: `sql_friendly` (the published label, 43 vault questions),
`crossnote_sql` (labelled cross-note questions, the counting and ordering reading of
the report item, 24) and `gold_reachable` (a gold query answers it exactly, 51).
A question sent to SQL that the target does not list is a false positive; its
`sql_outcome` (lrr.next.router.gold) says whether that is harmless.
"""

from __future__ import annotations

import re

from lrr.next.common import paired_row, same_code
from lrr.stats import interval

# Generic English counting and ordering words. Frozen before any run of this code;
# the full pattern was piloted on the test questions while the design was written,
# which every keyword row discloses (`seen_on_test`).
COUNT_WORDS = r"how many|number of|count|total|combined|sum|average"
ORDER_WORDS = (r"earliest|earlier|latest|most recent|first|last|longest|shortest|oldest|"
               r"newest|largest|smallest|highest|lowest|before|after")
K_FULL = re.compile(rf"\b({COUNT_WORDS}|{ORDER_WORDS})\b", re.IGNORECASE)
K_COUNT = re.compile(rf"\b({COUNT_WORDS})\b", re.IGNORECASE)
K_ORDER = re.compile(rf"\b({ORDER_WORDS})\b", re.IGNORECASE)
PATTERNS = {"K_FULL": K_FULL, "K_COUNT": K_COUNT, "K_ORDER": K_ORDER}
PRIMARY_PATTERN = "K_FULL"  # the report item names counting, the decision row ordering

# H1 decision rule: at most one in five questions sent to SQL may be one the label
# says SQL cannot answer, and at most one in ten MuSiQue questions (no structured
# data at all) may be sent there. Both are read from interval bounds.
PRECISION_BAR = 0.80
MUSIQUE_FP_BAR = 0.10
TARGETS = ("sql_friendly", "crossnote_sql", "gold_reachable")
PRIMARY_TARGET = {"keyword": "crossnote_sql", "classifier": "sql_friendly",
                  "label_oracle": "sql_friendly"}
HARMLESS = frozenset({"gold_answers", "no_rows"})
NOTES = {
    "keyword": "pattern written by an author who had seen the templates and piloted on "
               "the test questions before it was frozen",
    "classifier": "trained on other seeds of the same templates; dropping training texts "
                  "equal to test texts removed every False example of 'Who leads Project "
                  "X?', because build_unanswerable names its ghost projects the same way "
                  "for every seed; a fit without standardisation was once scored on the "
                  "test questions; a 2-seed fit was scored on the test questions during the "
                  "code trial and again in its review, and no setting was changed after "
                  "either look",
    "label_oracle": "routes by the label itself; the upper bound for a classifier of it",
}


def keyword_route(question: str, pattern: re.Pattern[str]) -> bool:
    return pattern.search(question) is not None


def targets(q: dict, gold_ids: set[str]) -> dict[str, bool]:
    label = bool(q["sql_friendly"])
    return {"sql_friendly": label, "crossnote_sql": label and q["type"] == "cross-note",
            "gold_reachable": q["id"] in gold_ids}


def route_rows(corpus: str, router: str, setting: str, primary: bool, questions: list[dict],
               routed: list[bool], scores: list[float | None], gold_ids: set[str],
               outcomes: dict[str, str], base: dict) -> list[dict]:
    """One raw row per question. `sql_outcome` is filled for questions sent to SQL."""
    return [{**base, "corpus": corpus, "router": router, "setting": setting,
             "primary": primary, "seen_on_test": router == "keyword", "id": q["id"],
             "type": q["type"], "subtype": q["subtype"], **targets(q, gold_ids),
             "routed_sql": bool(sent), "score": score,
             "sql_outcome": outcomes.get(q["id"], "unknown") if sent else None}
            for q, sent, score in zip(questions, routed, scores, strict=True)]


def confusion(rows: list[dict], target: str) -> dict[str, int]:
    tp = sum(1 for r in rows if r["routed_sql"] and r[target])
    fp = [r for r in rows if r["routed_sql"] and not r[target]]
    fn = sum(1 for r in rows if not r["routed_sql"] and r[target])
    tn = sum(1 for r in rows if not r["routed_sql"] and not r[target])
    return {"tp": tp, "fp": len(fp), "fn": fn, "tn": tn,
            "fp_harmless": sum(1 for r in fp if r["sql_outcome"] in HARMLESS)}


def share(values: list[float], name: str) -> dict:
    """A proportion with its Wilson interval and its n; empty cells for n 0."""
    cell = interval(values)
    if not values:
        return {name: None, f"{name}_low": None, f"{name}_high": None, f"{name}_n": 0}
    return {name: round(cell.mean, 6), f"{name}_low": round(cell.low, 6),
            f"{name}_high": round(cell.high, 6), f"{name}_n": len(values)}


def line(rows: list[dict], target: str) -> dict:
    """Precision, recall and false-positive rate of one router setting on one target."""
    counts = confusion(rows, target)
    sent = [float(r[target]) for r in rows if r["routed_sql"]]
    found = [float(r["routed_sql"]) for r in rows if r[target]]
    negatives = [float(r["routed_sql"]) for r in rows if not r[target]]
    unknown = counts["fp"] - counts["fp_harmless"]
    precision, recall = share(sent, "precision"), share(found, "recall")
    f1 = (None if not counts["tp"] else
          round(2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"]), 6))
    return {"n": len(rows), "positives": len(found), "routed_sql": len(sent), **counts,
            **precision,
            "precision_excl_harmless": (round(counts["tp"] / (counts["tp"] + unknown), 6)
                                        if counts["tp"] + unknown else None),
            **recall, "f1": f1, **share(negatives, "fp_rate")}


def routing_table(rows: list[dict]) -> list[dict]:
    """One line per corpus, router, setting and target."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["corpus"], r["router"], r["setting"]), []).append(r)
    out = []
    for (corpus, router, setting), mine in groups.items():
        for target in TARGETS:
            out.append({"corpus": corpus, "router": router, "setting": setting,
                        "primary": mine[0]["primary"], "target": target,
                        "target_primary": PRIMARY_TARGET.get(router) == target,
                        **line(mine, target), "seen_on_test": mine[0]["seen_on_test"],
                        "note": NOTES.get(router, ""), **same_code(mine)})
    return with_h1(out)


def h1_outcome(precision_low: float, precision_high: float, fp_low: float,
               fp_high: float) -> str:
    """H1 by the rule fixed in the design: fail, pass, or not settled."""
    if precision_high < PRECISION_BAR or fp_low > MUSIQUE_FP_BAR:
        return "fail"
    if precision_low >= PRECISION_BAR and fp_high <= MUSIQUE_FP_BAR:
        return "pass"
    return "not_settled"


def with_h1(lines: list[dict]) -> list[dict]:
    """The H1 outcome on the primary classifier's vault line against `sql_friendly`,
    read with the MuSiQue false-positive rate of the same setting. That line also
    carries the MuSiQue bounds it was read from, because its own `fp_rate` bounds are
    the vault negatives' and a guard recomputes `h1` from one row."""
    def pick(corpus: str) -> dict | None:
        return next((r for r in lines if r["router"] == "classifier" and r["primary"]
                     and r["corpus"] == corpus and r["target"] == "sql_friendly"), None)

    vault, musique = pick("vault"), pick("musique")
    if vault is None or musique is None or vault["precision"] is None:
        return lines
    outcome = h1_outcome(vault["precision_low"], vault["precision_high"],
                         musique["fp_rate_low"], musique["fp_rate_high"])
    read_from = {"musique_n": musique["n"], "musique_routed_sql": musique["routed_sql"],
                 "musique_fp_rate_low": musique["fp_rate_low"],
                 "musique_fp_rate_high": musique["fp_rate_high"]}
    return [{**r, "h1": outcome, **read_from} if r is vault else r for r in lines]


def router_pairs(rows: list[dict], a: str, b: str, target: str) -> list[dict]:
    """Router a against router b on whether each vault question was routed as the
    target says (accuracy, exploratory), for the primary setting of each."""
    def correct(router: str) -> dict[str, float]:
        return {r["id"]: float(r["routed_sql"] == r[target]) for r in rows
                if r["router"] == router and r["primary"] and r["corpus"] == "vault"}

    first, second = correct(a), correct(b)
    ids = sorted(first.keys() & second.keys())
    if not ids:
        return []
    paired = paired_row([first[i] for i in ids], [second[i] for i in ids])
    behind = [r for r in rows if r["router"] in (a, b) and r["primary"]
              and r["corpus"] == "vault"]
    return [{"corpus": "vault", "router": a, "against": b, "target": target,
             "metric": "routed_correctly", **paired, "exploratory": True, **same_code(behind)}]

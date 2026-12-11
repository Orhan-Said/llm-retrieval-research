"""The answer tables of global_q: scores by arm, the paired contrasts, the sensitivity
runs and the division questions.

    python -m lrr.next.global_q.summary

Reads the answer rows of both corpora and writes results/summary/next_global_q__answers,
__contrasts, __sensitivity and __division (through `lrr.next.common.write_table`, each
row with the one code version of the rows behind it). With no answer rows, no table is
written and any old one is removed. It can be run again at any time; it calls no model.

Rules, fixed before any run. A question's score is its mean `primary` over the repeats
that scored it. A rejected, interrupted or failed row is never scored as a wrong
answer: it is counted under `rejected`, `errors` or `missing`, and the arm is
`complete` only when every planned question and repeat has a scored row. A contrast is
computed only when both arms are complete on every corpus-wide question; otherwise it
says which answers are missing and gives no difference. Means over the 18 corpus-wide
questions get the family-clustered bootstrap; the six division questions get
`lrr.stats.interval` (Wilson on the sum of fractional scores). A difference is
measurable when its 95% interval excludes zero; Holm's p is a column only.

Holm's adjustment runs over all six contrasts of a size, the family fixed before any
run. An incomplete contrast has no p, so it enters the adjustment as p = 1, which can
only raise the others' adjusted p; it gets no `p_holm` of its own.

Each arm has a row over all corpus-wide questions (kind "all"), one per answer kind,
and one over the list and theme questions ("list_theme"), the questions the no-LLM
`vocab_all` reference row covers, so the reference has a like-for-like arm row. The
summary sets' build cost is spread over every answer the arm scored, both scopes and
all repeats; the `_rc8k` arms read the same build and add none.

The tables refuse rows of more than one code version: the answers, the questions, the
summary sets behind the community arms and the judge's grades must all come from one.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable

from lrr.next.common import holm, raw_names, read_rows, same_code, table_path, write_table
from lrr.next.global_q import questions
from lrr.next.global_q.settings import (
    CONTRASTS,
    CORPORA,
    MATCH_SWEEP,
    NI_MARGIN,
    NONINFERIORITY,
    PRIMARY_ARMS,
    REPEATS,
    REREDUCE_SUFFIX,
    SLUG,
    SWEEP_ARMS,
)
from lrr.next.global_q.stats import cluster_interval, cluster_paired_diff
from lrr.stats import interval

Key = tuple[str, int, str]  # arm, repeat, question id


def planned_repeats(arm: str, repeats: int) -> int:
    return 1 if arm.removesuffix(REREDUCE_SUFFIX) in SWEEP_ARMS else repeats


def answer_rows(corpus: str) -> list[dict]:
    return [row for name in raw_names(SLUG, f"answers__{corpus}__")
            for row in read_rows(SLUG, name)]


def cells(rows: list[dict]) -> dict[Key, dict]:
    """One row per arm, repeat and question: the last scored row, else the last row."""
    out: dict[Key, dict] = {}
    for row in rows:
        key = (row["arm"], row["repeat"], row["id"])
        if key not in out or out[key].get("error") or not row.get("error"):
            out[key] = row
    return out


def state(cell: dict | None) -> str:
    if cell is None:
        return "missing"
    if not cell.get("error"):
        return "scored"
    if cell.get("rejected"):
        return "rejected"
    return "interrupted" if cell.get("interrupted") else "errors"


def per_question(table: dict[Key, dict], arm: str, qs: list[dict], repeats: int,
                 field: str = "primary") -> dict[str, float]:
    """Mean of `field` over the scored repeats of each question that has one."""
    out = {}
    for q in qs:
        values = [table[(arm, r, q["id"])][field] for r in range(repeats)
                  if state(table.get((arm, r, q["id"]))) == "scored"]
        values = [v for v in values if v is not None]
        if values:
            out[q["id"]] = sum(values) / len(values)
    return out


def _mean(values: list) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def build_cost(corpus: str, arm: str) -> float:
    """USD of the summary sets a community arm read (all sets of its level and target)."""
    if not arm.startswith("gq_community_"):
        return 0.0
    level, target = arm.removesuffix(REREDUCE_SUFFIX).removeprefix("gq_community_").split("_t")
    prefix = f"summaries__{corpus}__{level.upper()}__t{target}__s"
    return sum((float(row.get("usd") or 0.0) for name in raw_names(SLUG, prefix)
                for row in read_rows(SLUG, name)), 0.0)


ALL = "all"
LIST_THEME = "list_theme"  # the questions with an `all_vocab_f1`: list and theme


def build_per_answer(corpus: str, arm: str, table: dict[Key, dict], qs: list[dict],
                     repeats: int) -> float:
    """The build cost of the summary sets an arm read, over every answer it scored."""
    if arm.endswith(REREDUCE_SUFFIX):  # re-reduces the stored points of the same build
        return 0.0
    served = sum(state(table.get((arm, r, q["id"]))) == "scored"
                 for q in qs for r in range(repeats))
    build = build_cost(corpus, arm)
    return build / served if served and build else 0.0


def _arm_row(corpus: str, arm: str, scope: str, kind: str, mine: list[dict],
             table: dict[Key, dict], repeats: int, build_per_q: float) -> dict:
    keys = [(arm, r, q["id"]) for q in mine for r in range(repeats)]
    states = [state(table.get(key)) for key in keys]
    scored = [table[key] for key, s in zip(keys, states, strict=True) if s == "scored"]
    scores = per_question(table, arm, mine, repeats)
    family = {q["id"]: q["family"] for q in mine}
    values = [scores[q["id"]] for q in mine if q["id"] in scores]
    if scope == "corpus":
        cell = cluster_interval(values, [family[q["id"]] for q in mine if q["id"] in scores])
    else:
        cell = interval(values)
    predicted = sum(len(r.get("matched") or []) + len(r.get("unmatched") or []) for r in scored)
    unmatched = sum(len(r.get("unmatched") or []) for r in scored)
    seconds = [r["llm_s"] for r in scored if "llm_s" in r]
    return {"corpus": corpus, "arm": arm, "scope": scope, "kind": kind, "n": len(values),
            "questions": len(mine), "repeats": repeats, "primary": cell.mean,
            "primary_low": cell.low, "primary_high": cell.high, "interval": cell.method,
            **{field: _mean([r.get(field) for r in scored])
               for field in ("em", "vocab_f1", "tau_b", "within10", "abstained")},
            "unmatched_rate": unmatched / predicted if predicted else None,
            "rejected": states.count("rejected"), "errors": states.count("errors"),
            "interrupted": states.count("interrupted"), "missing": states.count("missing"),
            "usd_per_q": _mean([r["usd"] for r in scored]),
            "usd_build_per_q": build_per_q,
            "prompt_tokens_per_q": _mean([r.get("prompt_tokens") for r in scored]),
            "calls_per_q": _mean([len(r.get("calls") or []) for r in scored]),
            "llm_s_median": statistics.median(seconds) if seconds else None,
            "llm_s_min": min(seconds, default=None), "llm_s_max": max(seconds, default=None),
            "complete": all(s == "scored" for s in states)}


def arm_order(rows: list[dict]) -> list[str]:
    known = [*PRIMARY_ARMS, *SWEEP_ARMS]
    found = {row["arm"] for row in rows}
    rank = {arm: i for i, arm in enumerate(known)}
    return sorted(found, key=lambda arm: (rank.get(arm.removesuffix(REREDUCE_SUFFIX), 99), arm))


def question_groups(qs: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """(scope, kind, questions) of every row an arm gets, in table order."""
    corpus = [q for q in qs if q["scope"] == "corpus"]
    kinds = sorted({q["kind"] for q in corpus})
    listed = [q for q in corpus if q.get("all_vocab_f1") is not None]
    groups = [("corpus", ALL, corpus)]
    groups += [("corpus", kind, [q for q in corpus if q["kind"] == kind]) for kind in kinds]
    groups += [("corpus", LIST_THEME, listed)] if listed else []
    return [*groups, ("division", ALL, [q for q in qs if q["scope"] == "division"])]


def answers_table(corpus: str, rows: list[dict], qs: list[dict], repeats: int) -> list[dict]:
    """The rows of every arm (`question_groups`), and the no-LLM `vocab_all` reference
    over the list and theme questions (naming the whole vocabulary)."""
    table = cells(rows)
    out = []
    for arm in arm_order(rows):
        planned = planned_repeats(arm, repeats)
        build = build_per_answer(corpus, arm, table, qs, planned)
        out += [_arm_row(corpus, arm, scope, kind, mine, table, planned, build)
                for scope, kind, mine in question_groups(qs)]
    listed = [q for q in qs if q["scope"] == "corpus" and q.get("all_vocab_f1") is not None]
    if listed:
        cell = cluster_interval([q["all_vocab_f1"] for q in listed],
                                [q["family"] for q in listed])
        out.append({"corpus": corpus, "arm": "vocab_all", "scope": "corpus",
                    "kind": LIST_THEME, "n": len(listed),
                    "questions": len(listed), "repeats": 0, "primary": cell.mean,
                    "primary_low": cell.low, "primary_high": cell.high,
                    "interval": cell.method, "vocab_f1": cell.mean, "complete": True})
    return out


def contrast_row(corpus: str, a: str, b: str, hypothesis: str, rows: list[dict],
                 qs: list[dict], repeats: int) -> dict:
    """a minus b over the corpus-wide questions, refused unless both are complete."""
    table = cells(rows)
    mine = [q for q in qs if q["scope"] == "corpus"]
    head = {"corpus": corpus, "a": a, "b": b, "hypothesis": hypothesis,
            "questions": len(mine), "families": len({q["family"] for q in mine})}
    missing = [f"{arm} r{r} {q['id']}" for arm in (a, b) for q in mine
               for r in range(planned_repeats(arm, repeats))
               if state(table.get((arm, r, q["id"]))) != "scored"]
    if missing or not mine:
        return head | {"complete": False, "missing": ", ".join(missing)}
    first = per_question(table, a, mine, planned_repeats(a, repeats))
    second = per_question(table, b, mine, planned_repeats(b, repeats))
    left = [first[q["id"]] for q in mine]
    right = [second[q["id"]] for q in mine]
    found = cluster_paired_diff(left, right, [q["family"] for q in mine])
    return head | {"n": len(mine), "mean_a": sum(left) / len(left),
                   "mean_b": sum(right) / len(right), **found,
                   "measurable": found["low"] > 0 or found["high"] < 0,
                   "noninferior": (found["low"] > -NI_MARGIN
                                   if hypothesis in NONINFERIORITY else None),
                   "ahead": sum(x > y for x, y in zip(left, right, strict=True)),
                   "behind": sum(x < y for x, y in zip(left, right, strict=True)),
                   "complete": True, "missing": ""}


def holm_column(rows: list[dict]) -> list[dict]:
    """Holm's p over every contrast given, with an incomplete one counted as p = 1; only
    the complete ones get a `p_holm`."""
    adjusted = holm([row["p"] if row["complete"] else 1.0 for row in rows])
    return [row | {"p_holm": p} if row["complete"] else dict(row)
            for row, p in zip(rows, adjusted, strict=True)]


def contrasts_table(corpus: str, rows: list[dict], qs: list[dict], repeats: int) -> list[dict]:
    return holm_column([contrast_row(corpus, a, b, hyp, rows, qs, repeats)
                        for a, b, hyp in CONTRASTS])


def _means(table: dict[Key, dict], arm: str, qs: list[dict], repeat: int,
           field: Callable[[dict], float]) -> tuple[float | None, int]:
    values = [field(table[(arm, repeat, q["id"])]) for q in qs
              if state(table.get((arm, repeat, q["id"]))) == "scored"]
    return (sum(values) / len(values) if values else None), len(values)


def sensitivity_table(corpus: str, rows: list[dict], qs: list[dict]) -> list[dict]:
    """Every arm and repeat on the corpus-wide questions: under each matcher mode, and
    labelled by summary target, level and reduce cap where those apply."""
    table = cells(rows)
    mine = [q for q in qs if q["scope"] == "corpus"]
    out = []
    for arm in arm_order(rows):
        base = arm.removesuffix(REREDUCE_SUFFIX)
        for repeat in sorted({r for (a, r, _) in table if a == arm}):
            for mode in MATCH_SWEEP:
                value, n = _means(table, arm, mine, repeat, lambda r, m=mode: r["sweep"][str(m)])
                out.append({"corpus": corpus, "kind": "match", "arm": arm,
                            "setting": str(mode), "repeat": repeat, "primary": value, "n": n})
            value, n = _means(table, arm, mine, repeat, lambda r: r["primary"])
            labels = [("reduce", "8000" if arm != base else "90000")]
            if base.startswith("gq_community_"):
                level, target = base.removeprefix("gq_community_").split("_t")
                labels += [("target", target), ("level", level.upper())]
            out += [{"corpus": corpus, "kind": kind, "arm": arm, "setting": setting,
                     "repeat": repeat, "primary": value, "n": n} for kind, setting in labels]
    return out


def division_table(corpus: str, rows: list[dict], qs: list[dict], repeats: int) -> list[dict]:
    table = cells(rows)
    mine = [q for q in qs if q["scope"] == "division"]
    out = []
    for arm in arm_order(rows):
        values = list(per_question(table, arm, mine, planned_repeats(arm, repeats)).values())
        cell = interval(values)
        out.append({"corpus": corpus, "arm": arm, "n": len(values), "primary": cell.mean,
                    "primary_low": cell.low, "primary_high": cell.high})
    return out


def stamped(rows: list[dict], made: dict[str, str]) -> list[dict]:
    return [row | made for row in rows]


def rows_behind(corpus: str) -> list[dict]:
    """The summary sets and the judge's grades of a corpus: they must come from the code
    version of its answers."""
    return [row for prefix in (f"summaries__{corpus}__", f"judge__{corpus}__")
            for name in raw_names(SLUG, prefix) for row in read_rows(SLUG, name)]


def main() -> None:
    remove_tables_of = ("answers", "contrasts", "sensitivity", "division")
    tables: dict[str, list[dict]] = {name: [] for name in remove_tables_of}
    raw: list[dict] = []
    for corpus in CORPORA:
        rows = answer_rows(corpus)
        if not rows:
            print(f"summary {corpus}: no answer rows", flush=True)
            continue
        qs = questions.load(corpus)
        shas = {row.get("questions_sha") for row in rows if not row.get("error")}
        if shas - {questions.questions_sha(qs)}:
            raise ValueError(f"{corpus}: answer rows scored against another question set")
        raw += rows + qs + rows_behind(corpus)
        repeats = REPEATS[corpus]
        tables["answers"] += answers_table(corpus, rows, qs, repeats)
        tables["contrasts"] += contrasts_table(corpus, rows, qs, repeats)
        tables["sensitivity"] += sensitivity_table(corpus, rows, qs)
        tables["division"] += division_table(corpus, rows, qs, repeats)
        print(f"summary {corpus}: {len(rows)} answer rows", flush=True)
    if not raw:  # only this module's tables go; the no-LLM tables stay
        removed = [name for name in remove_tables_of if table_path(SLUG, name).exists()]
        for name in removed:
            write_table(SLUG, name, [])  # no rows removes the file
        print(f"no answer rows: {len(removed)} old tables removed", flush=True)
        return
    made = same_code(raw)
    for name, rows in tables.items():
        path = write_table(SLUG, name, stamped(rows, made))
        print(f"{name}: {len(rows)} rows -> {path}", flush=True)


if __name__ == "__main__":
    main()

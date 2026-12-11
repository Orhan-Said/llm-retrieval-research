"""The routed system composed from the main run's rows (H3, needs the paid run).

A live routed arm would make the same calls the main run already made: text2sql on
a question sent to SQL, the text arm on a question sent to text or on a fallback.
So for each repeat and question the composed system uses the text2sql slot, the
text arm's slot, or both on a fallback, and pays for every attempt either recorded,
failed and interrupted ones included, as `lrr.summary_generation.spend` counts them.
`always_text` composed by the same code must give the main summary's numbers for
the text arm (`self_check`), and the inputs are refused unless both arms are complete
for every question and repeat, come from one code version, and match the question
file.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from lrr.summary_generation import (
    Files,
    Generation,
    attempts,
    complete,
    per_question,
    planned_repeats,
    spend,
)

CORPUS = "vault-S"
SQL_ARM = "text2sql"
TEXT_ARM = "graph_expand"  # primary: highest recall@5 at every vault size
SWEEP_TEXT_ARMS = ("hybrid_rerank",)  # plus the best arm, chosen after the run
FALLBACK = "trace"
RULES = ("trace", "trace+not_found")
REPEATS = 3
QUESTION_FIELDS = ("type", "subtype", "answer_kind")
USD_DECIMALS = 6  # spend() rounds usd per question to this
SQL_CALL = "sql"  # the purpose lrr.arms.text2sql gives its query-writing call


@dataclass(frozen=True)
class Slot:
    row: dict | None  # last good row, else last non-interrupted error row, else None
    usd: float  # every recorded attempt, interrupted ones included
    calls: int


def slots(files: Files, corpus: str, arm: str) -> dict[int, dict[str, Slot]]:
    """Per repeat and question, what the arm left behind and what it cost."""
    out: dict[int, dict[str, Slot]] = {}
    for (file_corpus, file_arm, repeat), rows in sorted(files.items()):
        if (file_corpus, file_arm) != (corpus, arm):
            continue
        by_id: dict[str, list[dict]] = {}
        for r in rows:
            by_id.setdefault(r["id"], []).append(r)
        out[repeat] = {qid: _slot(mine) for qid, mine in by_id.items()}
    return out


def _slot(rows: list[dict]) -> Slot:
    good = [r for r in rows if not r.get("error")]
    failed = [r for r in rows if r.get("error") and not r.get("interrupted")]
    row = good[-1] if good else failed[-1] if failed else None
    return Slot(row, sum(r.get("usd", 0.0) for r in rows),
                sum(len(r.get("calls", [])) for r in rows))


def fallback_reason(row: dict | None, rule: str) -> str | None:
    """Why a question sent to SQL goes on to the text arm; None when it stays. Reads
    the trace (and, for `trace+not_found`, the abstention), never the answer."""
    if row is None or row.get("error"):
        return "error"
    trace = row.get("trace") or {}
    if trace.get("sql") is None:
        return "no_query"
    if trace.get("query_failed"):
        return "query_failed"
    if trace.get("rows") == 0:
        return "no_rows"
    if rule == "trace+not_found" and row.get("abstained") == 1.0:
        return "not_found"
    return None


def _scored(row: dict | None) -> bool:
    return row is not None and not row.get("error")


def compose(sql: dict[int, dict[str, Slot]], text: dict[int, dict[str, Slot]],
            routes: dict[str, bool], rule: str, text_arm: str,
            fallback: bool = True) -> list[dict]:
    """One row per repeat and question. `fallback=False` keeps the SQL row whatever
    happened, which is the raw text2sql arm (`sql_only`)."""
    if set(sql) != set(text):
        raise ValueError(f"the arms cover different repeats: {SQL_ARM} {sorted(sql)}, "
                         f"{text_arm} {sorted(text)}")
    empty = Slot(None, 0.0, 0)
    out = []
    for repeat in sorted(sql):
        for qid, to_sql in routes.items():
            used: list[tuple[str, Slot]] = []
            reason = None
            if to_sql:
                first = sql.get(repeat, {}).get(qid, empty)
                used.append((SQL_ARM, first))
                reason = fallback_reason(first.row, rule)
            if not to_sql or (reason and fallback):
                used.append((text_arm, text.get(repeat, {}).get(qid, empty)))
            end = used[-1][1].row
            scored = _scored(end)
            out.append({"repeat": repeat, "id": qid, "route": "sql" if to_sql else "text",
                        "fallback": bool(to_sql and reason and fallback),
                        "fallback_reason": reason, "source_arms": [arm for arm, _ in used],
                        "scored": scored,
                        # only interrupted rows: written only once a call was paid for
                        "interrupted_only": all(s.row is None and s.calls > 0
                                                for _, s in used),
                        **{f: (end or {}).get(f) if scored else None
                           for f in ("em", "f1", "abstained")},
                        "usd": sum(s.usd for _, s in used),
                        "llm_calls": sum(s.calls for _, s in used),
                        "source_code": (end or {}).get("code"),
                        "source_commit": (end or {}).get("commit")})
    return out


def question_scores(rows: list[dict], field: str) -> dict[str, float]:
    """Mean over a question's scored repeats; 0 for a question none of them scored,
    as `per_question` does for a question no repeat answered."""
    by_id: dict[str, list[float]] = {}
    for r in rows:
        values = by_id.setdefault(r["id"], [])
        if r["scored"]:
            values.append(r[field])
    return {qid: mean(values) if values else 0.0 for qid, values in sorted(by_id.items())}


def oracle(sql_first_rows: list[dict], text_rows: list[dict]) -> dict[str, float]:
    """Per question the better of the composed SQL path (with fallback) and the text
    arm, each a mean over repeats: every one-decision router scores one of the two."""
    first, text = question_scores(sql_first_rows, "em"), question_scores(text_rows, "em")
    return {qid: max(first[qid], text[qid]) for qid in text}


def check_same_code(*row_sets: list[dict]) -> str:
    codes = {r.get("code") for rows in row_sets for r in rows}
    if len(codes) != 1 or None in codes:
        raise ValueError(f"rows of more than one code version: {sorted(map(str, codes))}")
    return str(codes.pop())


def check_questions(rows: list[dict], questions: list[dict]) -> None:
    """Every row's id, type, subtype and answer kind as in the current question file."""
    known = {q["id"]: q for q in questions}
    for r in rows:
        if r["id"] not in known:
            raise ValueError(f"{r['id']}: not in the question file")
        for field in QUESTION_FIELDS:
            if r[field] != known[r["id"]][field]:
                raise ValueError(f"{r['id']}: {field} {r[field]!r} is "
                                 f"{known[r['id']][field]!r} in the question file")


def arm_rows(loaded: Generation, arm: str) -> list[dict]:
    return [r for (corpus, name, _), rows in loaded.files.items()
            if (corpus, name) == (CORPUS, arm) for r in rows]


def finished(loaded: Generation, arm: str, ids: set[str], repeats: int = REPEATS) -> bool:
    """Every question has a row in every planned repeat, and at least `repeats` are."""
    key = (CORPUS, arm)
    return set(range(repeats)) <= planned_repeats(loaded, key) and complete(loaded, key, ids)


def inputs(loaded: Generation, text_arm: str, questions: list[dict],
           repeats: int = REPEATS) -> tuple[dict[int, dict[str, Slot]],
                                            dict[int, dict[str, Slot]]]:
    """The slots of text2sql and the text arm, once every precondition holds."""
    ids = {q["id"] for q in questions}
    for arm in (SQL_ARM, text_arm):
        if not finished(loaded, arm, ids, repeats):
            raise ValueError(f"{arm} is not complete: every one of {len(ids)} questions "
                             f"needs a row in each of {repeats} repeats")
    # A repeat only one arm has would compose with an empty slot for the other.
    have = {arm: planned_repeats(loaded, (CORPUS, arm)) for arm in (SQL_ARM, text_arm)}
    if have[SQL_ARM] != have[text_arm]:
        raise ValueError(f"the arms cover different repeats: {SQL_ARM} "
                         f"{sorted(have[SQL_ARM])}, {text_arm} {sorted(have[text_arm])}")
    check_same_code(arm_rows(loaded, SQL_ARM), arm_rows(loaded, text_arm))
    check_questions(arm_rows(loaded, SQL_ARM) + arm_rows(loaded, text_arm), questions)
    return slots(loaded.files, CORPUS, SQL_ARM), slots(loaded.files, CORPUS, text_arm)


def self_check(loaded: Generation, text_arm: str, composed_text: list[dict],
               questions: list[dict]) -> dict:
    """always_text composed here against the main summary's numbers for the arm."""
    ids = {q["id"] for q in questions}
    key = (CORPUS, text_arm)
    never = set(loaded.unanswered.get(key, {}))
    theirs = per_question(loaded.runs.get(key, {}), ids, "em", never)
    mine = question_scores(composed_text, "em")
    differing = sorted(i for i in ids if theirs.get(i) != mine.get(i))
    usd = round(mean(r["usd"] for r in composed_text), USD_DECIMALS)
    return {"text_arm": text_arm, "n": len(mine), "em_equal": not differing,
            "usd_equal": usd == spend(attempts(loaded, key, ids))["usd_per_question"],
            "differing_ids": differing}


def best_text_arm(loaded: Generation, questions: list[dict]) -> str | None:
    """The complete non-SQL arm with the highest vault-S exact match, chosen after the
    run; None before any such arm is complete. A partly run arm is not ranked: its mean
    over a subset of questions is not comparable."""
    ids = {q["id"] for q in questions}

    def em(arm: str) -> float:
        never = set(loaded.unanswered.get((CORPUS, arm), {}))
        scores = per_question(loaded.runs[(CORPUS, arm)], ids, "em", never)
        return mean(scores.values()) if scores else 0.0

    arms = sorted(arm for corpus, arm in loaded.runs if corpus == CORPUS and arm != SQL_ARM
                  and finished(loaded, arm, ids))
    return max(arms, key=lambda arm: (em(arm), arm)) if arms else None


def first_call_cost(loaded: Generation) -> dict:
    """The measured cost of R3's routing decision: text2sql's first call, the one that
    writes the query or answers NO_QUERY, averaged over every vault-S attempt that made
    one (failed attempts included, as they were paid for)."""
    first = [r["calls"][0] for r in arm_rows(loaded, SQL_ARM)
             if r.get("calls") and r["calls"][0]["purpose"] == SQL_CALL]
    return {"corpus": CORPUS, "arm": SQL_ARM, "first_calls": len(first),
            "first_call_usd_mean": round(mean(c["usd"] for c in first), USD_DECIMALS)
            if first else None}

"""The compose stage: the routed system built from the main paid run's rows (H3).

Until the paid run has written generation rows there is nothing to compose: the
stage says so in one line and exits with status 0. Once rows exist, the primary
text arm must pass every precondition (`compose.inputs`) or the stage refuses with
status 2 and the reason; a sweep arm that fails one gets a `skipped` line instead.
The routes are the llm-free stage's primary vault routes, which must come from the
same code as this stage. The stage also records the mean cost of text2sql's first
call, R3's routing decision (`llm_router`).
"""

from __future__ import annotations

from lrr.corpus import load_questions
from lrr.next.common import read_rows, run_base, write_rows
from lrr.next.router import compose
from lrr.next.router.compose import CORPUS, FALLBACK, RULES, SQL_ARM, SWEEP_TEXT_ARMS, TEXT_ARM
from lrr.summary_generation import Generation, load_generation

SLUG = "router"
PRIMARY_ROUTERS = ("keyword", "classifier", "label_oracle")
QUESTION_FIELDS = ("type", "subtype", "answer_kind")


class Refused(Exception):
    """A precondition of the primary comparison does not hold."""


def stored_routes(code: str) -> dict[tuple[str, str], dict[str, bool]]:
    rows = [r for r in read_rows(SLUG, "routes") if r["corpus"] == "vault" and r["primary"]
            and r["router"] in PRIMARY_ROUTERS]
    if not rows:
        raise Refused("no routes: run the llm-free stage first")
    codes = {r["code"] for r in rows}
    if codes != {code}:
        raise Refused(f"the routes come from code {sorted(codes)}, this stage is {code}; "
                      "rerun the llm-free stage")
    out: dict[tuple[str, str], dict[str, bool]] = {}
    for r in rows:
        out.setdefault((r["router"], r["setting"]), {})[r["id"]] = r["routed_sql"]
    return out


def text_arms(loaded: Generation, questions: list[dict]) -> list[tuple[str, bool]]:
    """(arm, chosen after the run): the primary arm, the sweep arm, the best arm."""
    best = compose.best_text_arm(loaded, questions)
    arms = [(TEXT_ARM, False), *((arm, False) for arm in SWEEP_TEXT_ARMS)]
    named = {arm for arm, _ in arms}
    return arms + ([(best, True)] if best is not None and best not in named else [])


def composed_rows(sql: dict, text: dict, arm: str, chosen: bool,
                  routes: dict[tuple[str, str], dict[str, bool]], questions: list[dict],
                  base: dict) -> list[dict]:
    """Every router under both fallback rules for one text arm, and the oracle."""
    ids = [q["id"] for q in questions]
    fields = {q["id"]: {f: q[f] for f in QUESTION_FIELDS} for q in questions}
    plans = [(router, setting, True, sent, True) for (router, setting), sent in routes.items()]
    plans += [("always_text", "none", True, dict.fromkeys(ids, False), True),
              ("sql_first", "all", True, dict.fromkeys(ids, True), True),
              ("sql_only", "all", True, dict.fromkeys(ids, True), False)]
    out = []
    for rule in RULES:
        made = {}
        for router, setting, primary, sent, fallback in plans:
            rows = compose.compose(sql, text, sent, rule, arm, fallback)
            made[router] = rows
            out += [{**base, "corpus": CORPUS, "router": router, "setting": setting,
                     "primary": primary, "text_arm": arm, "chosen_after_run": chosen,
                     "fallback_rule": rule, **fields[r["id"]], **r} for r in rows]
        best = compose.oracle(made["sql_first"], made["always_text"])
        out += [{**base, "corpus": CORPUS, "router": "oracle", "setting": "max",
                 "primary": True, "text_arm": arm, "chosen_after_run": chosen,
                 "fallback_rule": rule, **fields[qid], "repeat": None, "id": qid,
                 "route": "best", "fallback": False, "fallback_reason": None,
                 "source_arms": [], "scored": True, "interrupted_only": False, "em": score,
                 "f1": None, "abstained": None, "usd": None, "llm_calls": None,
                 "source_code": None, "source_commit": None} for qid, score in best.items()]
    return out


def run_compose() -> int:
    loaded = load_generation()
    if not loaded.runs:
        print("compose: no generation rows yet (the paid run has not happened); "
              "nothing composed, no table written")
        return 0
    base = run_base(stage="compose", slug=SLUG)
    questions = load_questions(CORPUS)
    try:
        routes = stored_routes(base["code"])
        rows, checks = [], []
        for arm, chosen in text_arms(loaded, questions):
            try:
                sql, text = compose.inputs(loaded, arm, questions)
            except ValueError as reason:
                if arm == TEXT_ARM:
                    raise Refused(str(reason)) from reason
                checks.append({**base, "text_arm": arm, "skipped": str(reason)})
                print(f"compose {arm}: skipped, {reason}", flush=True)
                continue
            made = composed_rows(sql, text, arm, chosen, routes, questions, base)
            always = [r for r in made if r["router"] == "always_text"
                      and r["fallback_rule"] == FALLBACK]
            check = compose.self_check(loaded, arm, always, questions)
            checks.append({**base, **check, "chosen_after_run": chosen})
            rows += made
            print(f"compose {arm}: {len(made)} rows, self-check em {check['em_equal']} "
                  f"usd {check['usd_equal']}", flush=True)
    except Refused as reason:
        print(f"compose refused: {reason}")
        return 2
    cost = {**base, **compose.first_call_cost(loaded)}
    write_rows(SLUG, "composed", rows)
    write_rows(SLUG, "composed_check", checks)
    write_rows(SLUG, "llm_router", [cost])
    print(f"compose: {len(rows)} rows from {SQL_ARM} and {len(checks)} text arms; "
          f"{SQL_ARM}'s first call {cost['first_call_usd_mean']} usd on average over "
          f"{cost['first_calls']} calls")
    return 0

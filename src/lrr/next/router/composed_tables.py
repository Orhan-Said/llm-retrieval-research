"""Summary lines of the composed routed system (H3): accuracy, cost and fallbacks per
router, paired differences against the text arm alone, the cost of wrong routes, and
what the LLM router's first call would cost on the MuSiQue questions sent to SQL.

Only one comparison is primary, fixed before the run: the classifier router at its
primary setting, fallback rule `trace`, text arm `graph_expand`, all 180 questions,
exact match. Every other line is exploratory and says so.
"""

from __future__ import annotations

from statistics import mean

from lrr.next.common import paired_row, same_code
from lrr.next.router.compose import FALLBACK, TEXT_ARM, question_scores
from lrr.stats import interval

BASELINE = "always_text"
FIRST = "sql_first"
Key = tuple[str, str, str, str, str]  # corpus, router, setting, text arm, fallback rule


def question_groups(questions: list[dict]) -> dict[str, set[str]]:
    """All questions, answerable, unanswerable, and each answerable type."""
    out: dict[str, set[str]] = {"all": {q["id"] for q in questions}}
    for q in questions:
        group = "unanswerable" if q["answer_kind"] == "none" else "answerable"
        out.setdefault(group, set()).add(q["id"])
        if group == "answerable":
            out.setdefault(q["type"], set()).add(q["id"])
    return out


def _by_key(rows: list[dict]) -> dict[Key, list[dict]]:
    out: dict[Key, list[dict]] = {}
    for r in rows:
        key = (r["corpus"], r["router"], r["setting"], r["text_arm"], r["fallback_rule"])
        out.setdefault(key, []).append(r)
    return out


def _find(keyed: dict[Key, list[dict]], router: str, corpus: str, text_arm: str,
          rule: str) -> list[dict] | None:
    """The rows of `router` with the same corpus, text arm and fallback rule."""
    return next((part for key, part in keyed.items()
                 if key[1] == router and key[0] == corpus and key[3:] == (text_arm, rule)),
                None)


def _mean(values: list) -> float | None:
    return None if not values or any(v is None for v in values) else round(mean(values), 6)


def _line(mine: list[dict], ids: set[str]) -> dict:
    part = [r for r in mine if r["id"] in ids]
    em = question_scores(part, "em")
    per_id: dict[str, list[dict]] = {}
    for r in part:
        per_id.setdefault(r["id"], []).append(r)
    dropped = sum(1 for rows in per_id.values() if all(r["interrupted_only"] for r in rows))
    kept = [em[i] for i in em if not all(r["interrupted_only"] for r in per_id[i])]
    cell = interval(kept)
    sent = [r for r in part if r["route"] == "sql"]
    f1 = (None if any(r["f1"] is None and r["scored"] for r in part)
          else question_scores(part, "f1"))
    return {"n": len(kept), "dropped": dropped, "complete": len(kept) == len(ids),
            "em": round(cell.mean, 6) if kept else None,
            "em_low": round(cell.low, 6) if kept else None,
            "em_high": round(cell.high, 6) if kept else None,
            "f1": round(mean(f1.values()), 6) if f1 else None,
            "routed_sql_share": round(len({r["id"] for r in sent}) / len(per_id), 6)
            if per_id else None,
            "fallback_share": round(sum(r["fallback"] for r in sent) / len(sent), 6)
            if sent else None,
            "usd_per_question": _mean([r["usd"] for r in part]),
            "llm_calls": _mean([r["llm_calls"] for r in part]),
            "source_code": "|".join(sorted({str(r["source_code"]) for r in part
                                            if r["source_code"]}))}


def composed_table(rows: list[dict], questions: list[dict]) -> list[dict]:
    """One line per router, setting, text arm, fallback rule and question group."""
    groups = question_groups(questions)
    out = []
    for (corpus, router, setting, text_arm, rule), mine in _by_key(rows).items():
        for name, ids in groups.items():
            out.append({"corpus": corpus, "router": router, "setting": setting,
                        "text_arm": text_arm, **_chosen(mine), "fallback_rule": rule,
                        "questions": name, **_line(mine, ids),
                        "exploratory": not _primary(mine[0]), **same_code(mine)})
    return out


def _chosen(rows: list[dict]) -> dict[str, bool]:
    """Whether the text arm was picked after the run (the best arm), which must stay
    beside every number read from it."""
    return {"chosen_after_run": bool(rows[0].get("chosen_after_run"))}


def _primary(row: dict) -> bool:
    return (row["router"] == "classifier" and bool(row.get("primary"))
            and row["text_arm"] == TEXT_ARM and row["fallback_rule"] == FALLBACK)


def composed_pairs(rows: list[dict], questions: list[dict]) -> list[dict]:
    """Each router against always_text with the same text arm and rule, per question
    group, on exact match (and F1 where every row has one)."""
    keyed = _by_key(rows)
    out = []
    for (corpus, router, setting, text_arm, rule), mine in keyed.items():
        base = _find(keyed, BASELINE, corpus, text_arm, rule)
        if router == BASELINE or base is None:
            continue
        for name, ids in question_groups(questions).items():
            for metric in ("em", "f1"):
                part = [r for r in mine if r["id"] in ids]
                if any(r[metric] is None and r["scored"] for r in part):
                    continue
                a = question_scores(part, metric)
                b = question_scores([r for r in base if r["id"] in ids], metric)
                both = sorted(a.keys() & b.keys())
                primary = _primary(mine[0]) and name == "all" and metric == "em"
                out.append({"corpus": corpus, "router": router, "setting": setting,
                            "text_arm": text_arm, **_chosen(mine), "fallback_rule": rule,
                            "against": BASELINE,
                            "questions": name, "metric": metric,
                            **paired_row([a[i] for i in both], [b[i] for i in both]),
                            "primary": primary, "exploratory": not primary,
                            **same_code(mine, base)})
    return out


def oracle_bounds(rows: list[dict]) -> bool:
    """Whether the oracle's per-question score is at least every router's, for each
    text arm and rule. A failure is a bug in composition, so it stops the summary."""
    keyed = _by_key(rows)
    for (corpus, router, _, text_arm, rule), mine in keyed.items():
        found = _find(keyed, "oracle", corpus, text_arm, rule)
        if found is None or router == "oracle":
            continue
        best = question_scores(found, "em")
        scores = question_scores(mine, "em")
        if router != "sql_only" and any(scores[i] > best[i] + 1e-12 for i in scores):
            raise ValueError(f"{router} ({text_arm}, {rule}) beats the oracle on a question")
    return True


def wrong_route_costs(rows: list[dict], target: dict[str, bool],
                      target_name: str = "gold_reachable") -> list[dict]:
    """What a router's false positives and false negatives cost against always_text:
    exact match on those questions (paired) and, for false positives, the extra usd.
    For a false negative the loss is what the SQL path would have scored there."""
    keyed = _by_key(rows)
    out = []
    for (corpus, router, setting, text_arm, rule), mine in keyed.items():
        if router in (BASELINE, "oracle", "sql_only"):
            continue
        base = _find(keyed, BASELINE, corpus, text_arm, rule)
        first = _find(keyed, FIRST, corpus, text_arm, rule)
        if base is None or first is None:
            continue
        sent = {r["id"]: r["route"] == "sql" for r in mine}
        wrong = {"false_positive": sorted(i for i, s in sent.items() if s and not target[i]),
                 "false_negative": sorted(i for i, s in sent.items() if not s and target[i])}
        for direction, ids in wrong.items():
            if not ids:
                continue
            chosen = set(ids)
            ours = mine if direction == "false_positive" else first
            a = question_scores([r for r in ours if r["id"] in chosen], "em")
            b = question_scores([r for r in base if r["id"] in chosen], "em")
            paired = paired_row([a[i] for i in ids], [b[i] for i in ids])
            fell = [r["fallback"] for r in mine if r["id"] in chosen and r["route"] == "sql"]
            extra = (_mean([r["usd"] for r in mine if r["id"] in chosen])
                     if direction == "false_positive" else None)
            base_usd = _mean([r["usd"] for r in base if r["id"] in chosen])
            out.append({"corpus": corpus, "router": router, "setting": setting,
                        "text_arm": text_arm, **_chosen(mine), "fallback_rule": rule,
                        "target": target_name,
                        "direction": direction, "n": len(ids),
                        "fell_back": round(sum(fell) / len(fell), 6) if fell else None,
                        "extra_usd_mean": (round(extra - base_usd, 6)
                                           if extra is not None and base_usd is not None
                                           else None),
                        "em_diff": paired["diff"], "em_diff_low": paired["low"],
                        "em_diff_high": paired["high"], "exploratory": True,
                        **same_code(mine, base, first)})
    return out


def llm_router_cost(cost: dict, routing: list[dict]) -> list[dict]:
    """What R3's routing call would cost on the MuSiQue questions an LLM-free router
    sends to SQL: there is no database there, so each costs at most that first call.
    One line per LLM-free router at its primary setting, from the routing lines."""
    sent = [r for r in routing if r["corpus"] == "musique" and r["primary"]
            and r["target"] == "sql_friendly" and r["router"] in ("classifier", "keyword")]
    usd = cost["first_call_usd_mean"]
    return [{"router": r["router"], "setting": r["setting"], "musique_n": r["n"],
             "musique_routed_sql": r["routed_sql"], "first_calls": cost["first_calls"],
             "first_call_usd_mean": usd,
             "musique_fp_usd": round(r["routed_sql"] * usd, 6) if usd is not None else None,
             **same_code([cost])} for r in sent]

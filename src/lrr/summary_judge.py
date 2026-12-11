"""Summary tables for the Ragas judge runs.

    python -m lrr.summary_judge   # writes results/summary/ragas.csv and judge_agreement.csv

In ragas.csv, `planned` counts the answers a metric was meant to grade: the good
generation rows of the repeats judged, cut to the judge's `--limit` sample when
every judged row and every recorded plan (lrr.judge.plans_path) was under one, and
to the rows the metric applies to (lrr.judge_rows.wanted_metrics; long-context
faithfulness only on its sample). `complete` is true when a rerun would grade
none of them again: each has a result for the metric, or was given up after
MAX_ATTEMPTS failures (`gave_up` counts those). A metric that failed fewer times
is still to grade, so it leaves the line incomplete. A judge run stopped at its
spend cap shows false, and so does a metric, or an arm, the cap kept from every
row: it still gets a line, with `n` 0.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

import numpy as np
from scipy.stats import rankdata

from lrr.corpus import load_questions
from lrr.judge_rows import answerable_ids, merge, plan_of, wanted_metrics
from lrr.stats import mean_ci
from lrr.store import read_rows
from lrr.summary import OUT, RAW, write_csv

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall",
           "answer_accuracy")
CORRECT_FROM = 0.75  # answer_accuracy at or above this counts as "the judge says correct"
Key = tuple[str, str, int, str]  # corpus, arm, repeat, judge
Runs = dict[tuple[str, str], dict[int, dict[str, dict]]]  # lrr.summary_generation.Runs
Plans = dict[Key, set[tuple[int, int]]]  # judge file -> (--limit, --long-context-sample)


def load_judged() -> dict[Key, dict[str, dict]]:
    """One row per question in each judge file, every attempt merged into it: a
    retry grades only the metrics that failed, and its usd adds to the earlier ones
    (lrr.judge_rows.merge)."""
    out: dict[Key, dict[str, dict]] = {}
    for path in sorted((RAW / "judge").glob("*.jsonl")):
        corpus, arm, repeat, judge = path.stem.split("__")
        out[corpus, arm, int(repeat.removeprefix("r")), judge] = merge(read_rows(path))
    return out


def load_plans() -> Plans:
    """The plan each judge invocation recorded per arm (lrr.judge.plans_path)."""
    out: Plans = defaultdict(set)
    for record in read_rows(RAW / "judge" / "plans" / "invocations.jsonl"):
        key = (record["corpus"], record["arm"], int(record["repeat"]), record["judge"])
        out[key].add(plan_of(record))
    return dict(out)


def meant(corpus: str, arm: str, generated: dict[str, dict],
          plans: set[tuple[int, int]]) -> dict[str, set[str]]:
    """Per metric, the ids of the generated answers the judge runs with these
    `plans` (lrr.judge_rows.plan_of) were meant to grade. Samples nest
    (lrr.sampling), so a run over every row (limit 0) or the largest limit stands
    for all of them."""
    limits = {limit for limit, _ in plans}
    largest = 0 if 0 in limits else max(limits, default=0)
    questions = load_questions(corpus) if largest or arm == "long_context" else []
    sample = answerable_ids(questions, largest)
    faithful = answerable_ids(questions, max((n for _, n in plans), default=0)) or set()
    out: dict[str, set[str]] = defaultdict(set)
    for i, row in generated.items():
        if sample is None or i in sample:
            for metric in wanted_metrics(row | {"arm": arm}, i in faithful):  # the file's arm
                out[metric].add(i)
    return out


def settled(row: dict, metric: str) -> bool:
    """A rerun would not grade `metric` of this merged row again: it has a result
    (a value, or none without an error), or it was given up."""
    result = metric in row.get("scores", {}) and metric not in row.get("errors", {})
    return result or metric in row.get("gave_up", [])


def coverage(judged: dict[Key, dict[str, dict]], generated: Runs,
             plans: Plans) -> dict[tuple, tuple[int, bool]]:
    """(corpus, arm, judge, metric) -> (answers planned, every one settled)."""
    planned: dict[tuple, int] = defaultdict(int)
    whole: dict[tuple, bool] = defaultdict(lambda: True)
    for (corpus, arm, repeat, judge) in sorted(judged.keys() | plans.keys()):
        rows = judged.get((corpus, arm, repeat, judge), {})
        meant_by = plans.get((corpus, arm, repeat, judge), set()) | {
            plan for row in rows.values() for plan in row["plans"]}
        answers = generated.get((corpus, arm), {}).get(repeat, {})
        for metric, ids in meant(corpus, arm, answers, meant_by).items():
            key = (corpus, arm, judge, metric)
            planned[key] += len(ids)
            whole[key] &= all(settled(rows.get(i, {}), metric) for i in ids)
    return {key: (count, whole[key]) for key, count in planned.items()}


def rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def ragas_table(judged: dict[Key, dict[str, dict]], generated: Runs | None = None,
                plans: Plans | None = None) -> list[dict]:
    """Per corpus, arm, judge and metric: the mean over the answers that metric
    scored (n), beside the answers judged at all, so a metric graded on a sample
    (long-context faithfulness, the second judge) cannot pass for full coverage.
    An answer whose only grade was interrupted (lrr.judge) was not judged, but
    judge_usd, everything the judge was paid for that arm, still counts its cost.
    `generated` is lrr.summary_generation's runs and `plans` the judge's recorded
    plans (load_plans), each read from disk when not given."""
    if generated is None:
        from lrr.summary_generation import load_generation  # it imports this module

        generated = load_generation().runs
    covered = coverage(judged, generated, load_plans() if plans is None else plans)
    pooled: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for (corpus, arm, _repeat, judge), rows in judged.items():
        pooled[corpus, arm, judge].extend(rows.values())
    for corpus, arm, judge, _metric in covered:  # an arm the cap kept from every row
        pooled.setdefault((corpus, arm, judge), [])
    out = []
    for (corpus, arm, judge), rows in pooled.items():
        for metric in METRICS:
            values = [r["scores"][metric] for r in rows if r["scores"].get(metric) is not None]
            failed = sum(metric in r.get("errors", {}) or (metric in r["scores"]
                                                           and r["scores"][metric] is None)
                         for r in rows)
            planned, whole = covered.get((corpus, arm, judge, metric), (0, True))
            if not values and not failed and not planned:
                continue
            value, low, high = mean_ci(values) if values else (None, None, None)
            out.append({"corpus": corpus, "arm": arm, "judge": judge, "metric": metric,
                        "n": len(values), "answers": sum(bool(r["attempts"]) for r in rows),
                        "planned": planned, "complete": whole,
                        "mean": rounded(value), "low": rounded(low), "high": rounded(high),
                        "not_scored": failed,
                        "gave_up": sum(metric in r.get("gave_up", []) for r in rows),
                        "judge_usd": round(sum(r["usd"] for r in rows), 4)})
    return out


def shared_scores(judged: dict[Key, dict[str, dict]], a: str, b: str,
                  metric: str) -> list[tuple[float, float]]:
    """Scores both judges gave to the same answer."""
    pairs = []
    for (corpus, arm, repeat, judge), rows in judged.items():
        other = judged.get((corpus, arm, repeat, b), {}) if judge == a else {}
        for i in rows.keys() & other.keys():
            x, y = rows[i]["scores"].get(metric), other[i]["scores"].get(metric)
            if x is not None and y is not None:
                pairs.append((x, y))
    return pairs


def judge_agreement(judged: dict[Key, dict[str, dict]]) -> list[dict]:
    """Two judges on the same answers: how far apart their scores are."""
    judges = sorted({key[3] for key in judged})
    out = []
    for a_index, a in enumerate(judges):
        for b in judges[a_index + 1:]:
            for metric in METRICS:
                pairs = shared_scores(judged, a, b, metric)
                if len(pairs) < 2:
                    continue
                xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
                constant = len(set(xs)) == 1 or len(set(ys)) == 1
                # Spearman's rho is the Pearson correlation of the (tie-averaged) ranks.
                rank = None if constant else round(
                    float(np.corrcoef(rankdata(xs), rankdata(ys))[0, 1]), 4)
                out.append({"judge_a": a, "judge_b": b, "metric": metric, "n": len(pairs),
                            "mean_a": round(mean(xs), 4), "mean_b": round(mean(ys), 4),
                            "mean_abs_diff": round(mean(abs(x - y) for x, y in pairs), 4),
                            "spearman": rank})
    return out


def accuracy_vs_exact_match(judged: dict[Key, dict[str, dict]],
                            generated: dict[tuple[str, str], dict[int, dict[str, dict]]]) -> list[dict]:
    """Does the judge's answer_accuracy agree with the deterministic exact-match score?"""
    tally: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for (corpus, arm, repeat, judge), rows in judged.items():
        answers = generated.get((corpus, arm), {}).get(repeat, {})
        for i, row in rows.items():
            score = row["scores"].get("answer_accuracy")
            if score is not None and i in answers:
                tally[judge].append((score >= CORRECT_FROM, answers[i]["em"] == 1.0))
    out = []
    for judge, pairs in sorted(tally.items()):
        out.append({"judge": judge, "n": len(pairs),
                    "agree": round(mean(a == b for a, b in pairs), 4),
                    "judge_yes_em_no": sum(a and not b for a, b in pairs),
                    "judge_no_em_yes": sum(b and not a for a, b in pairs)})
    return out


def main() -> None:
    from lrr.summary_generation import load_generation

    judged = load_judged()
    if not judged:
        print("no judge rows yet")
        return
    generated = load_generation().runs
    print(write_csv(OUT / "ragas.csv", ragas_table(judged, generated)))
    agreement = judge_agreement(judged)
    if agreement:
        print(write_csv(OUT / "judge_agreement.csv", agreement))
    against = accuracy_vs_exact_match(judged, generated)
    if against:
        print(write_csv(OUT / "judge_vs_exact_match.csv", against))


if __name__ == "__main__":
    main()

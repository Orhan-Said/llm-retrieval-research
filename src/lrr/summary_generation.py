"""Summary tables for the generation runs.

    python -m lrr.summary_generation   # writes results/summary/generation*.csv and costs.csv

A question's score is its mean over the repeats that answered it. A question that
no repeat answered (every attempt failed) scores 0, as a wrong answer would: an
arm whose hardest questions fail must not score higher than one that answered
them wrongly, and each group says how many such questions it had (`unanswered`).
Intervals over questions are Wilson intervals (lrr.stats.interval). They take a
question's score as a share, which overstates the variance of a score that is not
0 or 1 (F1, or a mean over repeats), so they are wide rather than narrow for those.
`em_sd_runs` is the spread of the per-repeat means, which is the noise from running
the same thing again.

`planned` is how many questions of the group the runs were meant to ask: the
whole question file, or the `--limit` sample (lrr.sampling) or `--ids` that every
row and every invocation's plan record (lrr.run_generation.plans_path) holds; a
row from before rows recorded it counts as a run over the whole file. `complete`
is true when every planned question has a row in every repeat that has a file or
was planned. A row with an error counts: the question was asked, and the line
scores it as wrong (`unanswered`, `unresolved_errors`) until a rerun, which asks
it again, answers it. A row interrupted from outside does not count. An arm or a
group the spend cap kept from writing any row still gets a line, with `n` 0, so
a stop at the cap shows as false and an `n` below `planned`. `code` lists the
code versions (lrr.retrieval.provenance) of the rows behind the line, so a line
built from two versions of the code shows both.

Cost columns count every attempt at a question, failed ones included, since each
was paid for. The one-off graph build is shown beside kg_rag (`one_off_usd`) and in
costs.csv (lrr.summary_costs), not spread over its questions. How an arm behaved
(parsed answers, replies cut at max_tokens, failed SQL, what an agent looked at)
comes from lrr.summary_behaviour.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from statistics import mean, stdev

from lrr.corpus import load_questions
from lrr.sampling import stratified
from lrr.stats import mean_ci, paired_diff
from lrr.store import read_rows
from lrr.summary import OUT, RAW, write_csv
from lrr.summary_behaviour import answered, behaviour, call_tokens

BASELINE = "dense"
Runs = dict[tuple[str, str], dict[int, dict[str, dict]]]  # (corpus, arm) -> repeat -> id -> row
Files = dict[tuple[str, str, int], list[dict]]  # (corpus, arm, repeat) -> every row recorded
Plans = dict[tuple[str, str], list[dict]]  # (corpus, arm) -> what each invocation meant to ask
SCORED = ("em", "f1")  # the fields a never-answered question scores 0 on
UNRECORDED = "unrecorded"  # the code of a row written before rows recorded it


@dataclass(frozen=True)
class Generation:
    runs: Runs  # the last good row per question in each file
    files: Files
    unanswered: dict[tuple[str, str], dict[str, dict]]  # no good row in any repeat: id -> row
    plans: Plans = field(default_factory=dict)  # lrr.run_generation.plans_path


def load_plans() -> Plans:
    out: Plans = defaultdict(list)
    for record in read_rows(RAW / "generation" / "plans" / "invocations.jsonl"):
        out[record["corpus"], record["arm"]].append(record)
    return dict(out)


def load_generation() -> Generation:
    files: Files = {}
    for path in sorted((RAW / "generation").glob("*__r*.jsonl")):
        corpus, arm, repeat = path.stem.split("__")
        files[corpus, arm, int(repeat.removeprefix("r"))] = read_rows(path)
    runs: Runs = defaultdict(dict)
    failed: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for (corpus, arm, repeat), rows in files.items():
        runs[corpus, arm][repeat] = {r["id"]: r for r in rows if not r.get("error")}
        # an interrupted row (lrr.run_generation) records spend, not the arm failing
        failed[corpus, arm].update({r["id"]: r for r in rows
                                    if r.get("error") and not r.get("interrupted")})
    unanswered = {key: {i: r for i, r in failed[key].items()
                        if not any(i in good for good in runs[key].values())} for key in runs}
    return Generation(dict(runs), files, unanswered, load_plans())


def groups(rows: list[dict]) -> dict[str, set[str]]:
    """Question ids by group: answerable, each answerable type, and unanswerable."""
    out: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["answer_kind"] == "none":
            out["unanswerable"].add(r["id"])
        else:
            out["answerable"].add(r["id"])
            out[r["type"]].add(r["id"])
    return out


def per_question(repeats: dict[int, dict[str, dict]], ids: set[str], field: str,
                 never: Collection[str] = ()) -> dict[str, float]:
    """Each question's mean over the repeats that answered it; a question in `never`
    (no repeat answered it) scores 0 on an answer score."""
    out = {}
    for i in sorted(ids):
        values = [rows[i][field] for rows in repeats.values() if i in rows and field in rows[i]]
        if values:
            out[i] = mean(values)
        elif i in never and field in SCORED:
            out[i] = 0.0
    return out


def repeats_of(loaded: Generation, key: tuple[str, str]) -> dict[int, dict[str, dict]]:
    """The good rows per repeat of an arm; none for an arm with no file."""
    return loaded.runs.get(key, {})


def run_means(loaded: Generation, key: tuple[str, str], ids: set[str]) -> list[float]:
    """Exact match per repeat over the questions that repeat tried; a never-answered
    question counts 0 in the repeats where it failed."""
    never = loaded.unanswered.get(key, {})
    out = []
    for repeat, rows in repeats_of(loaded, key).items():
        tried = {r["id"] for r in loaded.files[(*key, repeat)]} & ids
        scored = [rows[i]["em"] if i in rows else 0.0 for i in tried if i in rows or i in never]
        if scored:
            out.append(mean(scored))
    return out


def attempts(loaded: Generation, key: tuple[str, str], ids: set[str]) -> list[list[dict]]:
    """The rows recorded for each (repeat, question) tried: one list per attempt."""
    by_attempt: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for repeat in repeats_of(loaded, key):
        for r in loaded.files[(*key, repeat)]:
            if r["id"] in ids:
                by_attempt[repeat, r["id"]].append(r)
    return list(by_attempt.values())


def spend(tried: list[list[dict]]) -> dict:
    """Mean usd, tokens and model calls per question attempt, failed tries included;
    None for a group with no attempt."""
    if not tried:
        return dict.fromkeys(("usd_per_question", "input_tokens", "output_tokens", "llm_calls"))
    calls = [[c for r in rows for c in r.get("calls", [])] for rows in tried]
    used = [call_tokens(c) for c in calls]
    return {"usd_per_question": round(mean(sum(r.get("usd", 0.0) for r in rows)
                                           for rows in tried), 6),
            "input_tokens": round(mean(t[0] for t in used)),
            "output_tokens": round(mean(t[1] for t in used)),
            "llm_calls": round(mean(len(c) for c in calls), 2)}


def scores(repeats: dict[int, dict[str, dict]], ids: set[str], never: set[str]) -> dict:
    em, f1 = per_question(repeats, ids, "em", never), per_question(repeats, ids, "f1", never)
    if not em:  # a group the cap kept from every row: nothing to average
        return {"n": 0} | dict.fromkeys(("em", "em_low", "em_high", "f1", "f1_low", "f1_high"))
    em_mean, em_low, em_high = mean_ci(list(em.values()))
    f1_mean, f1_low, f1_high = mean_ci(list(f1.values()))
    return {"n": len(em), "em": round(em_mean, 4), "em_low": round(em_low, 4),
            "em_high": round(em_high, 4), "f1": round(f1_mean, 4),
            "f1_low": round(f1_low, 4), "f1_high": round(f1_high, 4)}


def planned(questions: list[dict], rows: list[dict]) -> list[dict]:
    """The questions the invocations that wrote `rows` were meant to ask. A row
    with neither a limit nor ids (or one written before rows recorded them) was
    meant for the whole file; samples nest (lrr.sampling), so the largest limit
    stands for all of them."""
    if any(not r.get("limit") and not r.get("ids") for r in rows):
        return list(questions)
    limit = max((r["limit"] for r in rows if not r.get("ids")), default=0)
    chosen = {q["id"] for q in stratified(questions, limit)} if limit else set()
    chosen |= {i for r in rows for i in r.get("ids") or ()}
    return [q for q in questions if q["id"] in chosen]


def planned_repeats(loaded: Generation, key: tuple[str, str]) -> set[int]:
    """The repeats that have a file, and those an invocation meant to run."""
    asked = max((int(p.get("repeats") or 0) for p in loaded.plans.get(key, [])), default=0)
    return set(repeats_of(loaded, key)) | set(range(asked))


def complete(loaded: Generation, key: tuple[str, str], meant: set[str]) -> bool:
    """Every planned question has a row in every repeat that has a file or was
    planned. A row interrupted from outside does not count: the question is still
    to be asked."""
    return all(meant <= {r["id"] for r in loaded.files.get((*key, repeat), [])
                         if not r.get("interrupted")}
               for repeat in planned_repeats(loaded, key))


def code_versions(loaded: Generation, key: tuple[str, str], ids: set[str]) -> str:
    """The distinct code versions of the rows behind a line, joined by '|'. A line
    no row reached names the code that planned it: the arm's plan records, or
    failing those the arm's other rows."""
    rows = [r for repeat in repeats_of(loaded, key) for r in loaded.files[(*key, repeat)]]
    behind = [r for r in rows if r["id"] in ids] or loaded.plans.get(key, []) or rows
    return "|".join(sorted({str(r.get("code") or UNRECORDED) for r in behind}))


def group_row(loaded: Generation, key: tuple[str, str], kind: str, ids: set[str],
              builds: dict[str, float], meant: set[str] | None = None) -> dict:
    """One line of generation.csv; `meant` is the group's planned question ids."""
    corpus, arm = key
    repeats, never = repeats_of(loaded, key), set(loaded.unanswered.get(key, {}))
    part = [r for rows in repeats.values() for r in rows.values() if r["id"] in ids]
    spread = run_means(loaded, key, ids)
    meant = ids if meant is None else meant
    return {
        "corpus": corpus, "arm": arm, "questions": kind, "repeats": len(repeats),
        "planned": len(meant), "complete": complete(loaded, key, meant),
        **scores(repeats, ids, never),
        "em_sd_runs": round(stdev(spread), 4) if len(spread) > 1 else None,
        "unanswered": len(ids & never),
        "unresolved_errors": len(never) if kind == "answerable" else "",
        **spend(attempts(loaded, key, ids)),
        "one_off_usd": builds.get(corpus) if arm == "kg_rag" else None,
        **answered(part),
        **behaviour(part, repeats, ids, never, kind),
        "code": code_versions(loaded, key, ids),
    }


def known(loaded: Generation, key: tuple[str, str]) -> list[dict]:
    """Every question the arm has a row for, good or failed, with its type."""
    good = [r for rows in repeats_of(loaded, key).values() for r in rows.values()]
    return good + list(loaded.unanswered.get(key, {}).values())


def planned_groups(loaded: Generation, key: tuple[str, str],
                   questions: list[dict]) -> dict[str, set[str]]:
    """The planned question ids of each group, from every row the arm recorded
    and every plan an invocation recorded for it."""
    rows = [r for repeat in repeats_of(loaded, key) for r in loaded.files[(*key, repeat)]]
    return groups(planned(questions, rows + loaded.plans.get(key, [])))


def generation_table(loaded: Generation, builds: dict[str, float]) -> list[dict]:
    """One row per corpus, arm and question group: every group with a row, then
    every planned group without one. `builds` is each corpus's one-off
    knowledge-graph cost (lrr.summary_costs.graph_builds)."""
    keys = list(loaded.runs) + [key for key in loaded.plans if key not in loaded.runs]
    files = {corpus: load_questions(corpus) for corpus, _ in keys}
    out = []
    for key in keys:
        meant = planned_groups(loaded, key, files[key[0]])
        seen = groups(known(loaded, key))
        kinds = list(seen) + [kind for kind in meant if kind not in seen]
        out.extend(group_row(loaded, key, kind, seen.get(kind, set()), builds,
                             meant.get(kind, set())) for kind in kinds)
    return out


def generation_pairs(loaded: Generation, baseline: str = BASELINE) -> list[dict]:
    """Each arm against the baseline on the questions both have a score for; a
    question an arm never answered is paired as a 0."""
    out = []
    for (corpus, arm), repeats in loaded.runs.items():
        base = loaded.runs.get((corpus, baseline))
        if arm == baseline or base is None:
            continue
        mine_never = set(loaded.unanswered[corpus, arm])
        base_never = set(loaded.unanswered[corpus, baseline])
        for kind, ids in groups(known(loaded, (corpus, arm))).items():
            for score in SCORED:
                mine = per_question(repeats, ids, score, mine_never)
                theirs = per_question(base, ids, score, base_never)
                both = sorted(set(mine) & set(theirs))
                if not both:
                    continue
                diff = paired_diff([mine[i] for i in both], [theirs[i] for i in both])
                out.append({"corpus": corpus, "arm": arm, "against": baseline, "questions": kind,
                            "n": len(both), "metric": score,
                            # + 0.0 writes a rounded -0.0 as 0.0: the sign of a zero
                            # must not hint at which arm is ahead
                            **{k: round(v, 4) + 0.0 for k, v in diff.items()}})
    return out


def main() -> None:
    # Imported here: lrr.summary_judge imports this module, and the graph cost
    # reader imports lrr.arms.kg, which loads torch.
    from lrr.summary_costs import cost_table, graph_builds
    from lrr.summary_judge import load_judged

    loaded = load_generation()
    if not loaded.runs:
        print("no generation rows yet")
        return
    print(write_csv(OUT / "generation.csv", generation_table(loaded, graph_builds())))
    pairs = generation_pairs(loaded)
    if pairs:
        print(write_csv(OUT / f"generation_vs_{BASELINE}.csv", pairs))
    print(write_csv(OUT / "costs.csv", cost_table(loaded, load_judged())))


if __name__ == "__main__":
    main()

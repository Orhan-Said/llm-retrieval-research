"""Three more answer tables, so that every number the report's text gives comes
from a table.

    python -m lrr.summary_answers   # writes results/summary/generation_{pairs,evidence,hops}.csv

generation_pairs.csv pairs every two arms that ran on the same corpus, over the
questions both have a score for, for each question group of
lrr.summary_generation.groups except "unanswerable" and for exact match and F1. Each
pair is computed exactly as generation_vs_dense.csv computes an arm against dense
(lrr.summary_generation.generation_pairs, called with each arm as the baseline),
so its rows against dense equal that table. Both orientations are stored, A against
B and B against A, so a template can look a pair up either way; they carry the
same p and the same p_holm. A difference, low or high that rounds to zero is
written as 0.0, never -0.0 (generation_pairs does that), so the two orientations
read alike. `ahead` and
`behind` count the questions whose mean over repeats is higher for `arm`, or for
`against`.

The family behind `p_holm` (Holm's adjustment, lrr.next.common.holm) is every
unordered pair of arms of one corpus, question group and metric, and `family` says
how many that is. Because the family is all pairs, no pair was picked after seeing
the results. The report's rule stays the unadjusted 95% interval; p_holm is a column
for readers who want a family-wise reading. The bootstrap's p cannot go below
2 / (draws + 1), about 0.0002 at 10,000 draws (lrr.stats.paired_diff), so an
adjusted p cannot go below the family size times that.

generation_evidence.csv splits the question-repeats of the answerable questions
(all of them, and each answerable type) by whether the arm showed every evidence
group, and by outcome: correct (exact match 1), said NOT_FOUND (abstained without
an exact match), or a wrong answer (neither). It reads the last good row per
question and repeat (lrr.summary_generation.load_generation). "Shown" is
`recall@5 == 1.0` in the answer row: lrr.run_generation scores the arm's ranked
notes (`docs`, each note once, best first) with lrr.metrics.recall_at_k, the share
of evidence groups with a note among the first five. A row without recall@5 (the
arm retrieved nothing) counts as missing. The generator was handed the top five
chunks (lrr.arms.simple.K). For parent_doc and graph_ppr those are five notes, the
first five of the ranking, so "shown" is exact. For the chunk arms (bm25, dense,
hybrid, hybrid_rerank, graph_expand, hyde, multi_query) two chunks can come from
one note, so the shown notes are the first one to five of the ranking: "shown"
is an upper bound on a note of every group being in front of the generator. In
neither case does a shown note mean its evidence passage was shown.

Arms whose rows carry no recall@5 are left out (closed_book and long_context
retrieve nothing to rank). So are the agents: an agent's rows record every note a
tool listed, in the order seen, which is not a top-5 list (`evidence_shown` covers
them in generation.csv). Two arms carry recall@5 and are still left out, because
their top five notes are not what they showed: kg_rag shows up to sixty graph
facts, each tagged with the note it came from, plus three passages, and ranks its
notes by fact weight; text2sql shows the whole query result and records as docs the
note titles that occur in it, in result order, only when there are any.

generation_hops.csv scores musique by hop count, with the groups the retrieval
summary uses (lrr.summary.group_of: a musique question's subtype, 2hop, 3hop or
4hop). A group is scored as lrr.summary_generation scores one: each question's
mean over repeats, a never-answered question as 0, and a Wilson interval.
"""

from __future__ import annotations

from collections import defaultdict

from lrr.next.common import holm
from lrr.summary import OUT, ahead_behind, group_of, write_csv
from lrr.summary_generation import (
    Generation,
    generation_pairs,
    groups,
    known,
    load_generation,
    per_question,
    repeats_of,
    scores,
)

LEFT_OUT = "unanswerable"
NOT_TOP_FIVE = ("kg_rag", "text2sql")  # carry recall@5 over a list that is not what they showed
HOP_CORPUS = "musique"  # the corpus whose groups are hop counts (lrr.summary.group_of)
SHARE = 4


def arms_of(loaded: Generation) -> dict[str, list[str]]:
    by_corpus: dict[str, list[str]] = defaultdict(list)
    for corpus, arm in loaded.runs:
        by_corpus[corpus].append(arm)
    return {corpus: sorted(arms) for corpus, arms in by_corpus.items()}


def question_means(loaded: Generation, key: tuple[str, str], kind: str,
                   score: str) -> dict[str, float]:
    """Each question's mean over repeats in one group, as generation_pairs pairs it."""
    ids = groups(known(loaded, key)).get(kind, set())
    return per_question(repeats_of(loaded, key), ids, score, set(loaded.unanswered[key]))


def with_counts(loaded: Generation, line: dict) -> dict:
    """A generation_pairs line with the questions on which each side is ahead."""
    corpus, kind, score = line["corpus"], line["questions"], line["metric"]
    mine = question_means(loaded, (corpus, line["arm"]), kind, score)
    theirs = question_means(loaded, (corpus, line["against"]), kind, score)
    both = sorted(set(mine) & set(theirs))
    return line | ahead_behind([mine[i] for i in both], [theirs[i] for i in both])


def ordered_pairs(loaded: Generation) -> list[dict]:
    """Every arm against every other arm of its corpus, both ways round."""
    baselines = sorted({arm for arms in arms_of(loaded).values() for arm in arms})
    lines = [line for baseline in baselines for line in generation_pairs(loaded, baseline)
             if line["questions"] != LEFT_OUT]
    return sorted((with_counts(loaded, line) for line in lines),
                  key=lambda r: (r["corpus"], r["arm"], r["against"]))


def family_of(line: dict) -> tuple:
    return line["corpus"], line["questions"], line["metric"]


def holm_columns(lines: list[dict]) -> dict[tuple, dict]:
    """p_holm and family size for each unordered pair, keyed by family and pair."""
    unique: dict[tuple, dict[frozenset, float]] = defaultdict(dict)
    for line in lines:
        unique[family_of(line)].setdefault(frozenset((line["arm"], line["against"])), line["p"])
    out = {}
    for family, members in unique.items():
        adjusted = holm(list(members.values()))
        for pair, p_holm in zip(members, adjusted, strict=True):
            out[family, pair] = {"p_holm": round(p_holm, SHARE), "family": len(members)}
    return out


def answer_pairs(loaded: Generation) -> list[dict]:
    """generation_pairs.csv: each ordered pair with Holm's column and its counts."""
    lines = ordered_pairs(loaded)
    adjusted = holm_columns(lines)
    out = []
    for line in lines:
        extra = adjusted[family_of(line), frozenset((line["arm"], line["against"]))]
        counts = {k: line[k] for k in ("ahead", "behind")}
        base = {k: v for k, v in line.items() if k not in counts}
        out.append(base | extra | counts)
    return out


def outcome(r: dict) -> str:
    if r["em"] == 1.0:
        return "correct"
    return "not_found" if r.get("abstained") else "wrong"


def share(part: int, whole: int) -> float | None:
    return round(part / whole, SHARE) if whole else None


def split(rows: list[dict]) -> dict:
    """The counts and shares of one evidence line, over question-repeat rows."""
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        side = "shown" if r.get("recall@5") == 1.0 else "missing"
        counts[side] += 1
        counts[f"{side}_{outcome(r)}"] += 1
    cells = {f"{side}{part}": counts[f"{side}{part}"] for side in ("shown", "missing")
             for part in ("", "_correct", "_not_found", "_wrong")}
    return {"attempts": len(rows), **cells,
            "correct_given_shown": share(counts["shown_correct"], counts["shown"]),
            "correct_given_missing": share(counts["missing_correct"], counts["missing"]),
            "not_found": share(counts["shown_not_found"] + counts["missing_not_found"],
                               len(rows)),
            "confident_wrong": share(counts["shown_wrong"] + counts["missing_wrong"],
                                     len(rows))}


def ranks_top_five(loaded: Generation, key: tuple[str, str]) -> bool:
    """An arm whose answer rows score the notes it showed with recall@5."""
    rows = [r for rows in repeats_of(loaded, key).values() for r in rows.values()]
    return key[1] not in NOT_TOP_FIVE and any("recall@5" in r for r in rows)


def evidence_table(loaded: Generation) -> list[dict]:
    """generation_evidence.csv: answerable question-repeats by evidence shown and outcome."""
    out = []
    for key in sorted(k for k in loaded.runs if ranks_top_five(loaded, k)):
        rows = [r for rows in repeats_of(loaded, key).values() for r in rows.values()]
        found = groups(rows)
        for kind in sorted(found, key=lambda k: (k != "answerable", k)):
            if kind != LEFT_OUT:
                part = [r for r in rows if r["id"] in found[kind]]
                out.append({"corpus": key[0], "arm": key[1], "questions": kind, **split(part)})
    return out


def hop_groups(loaded: Generation, key: tuple[str, str]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for r in known(loaded, key):
        out[group_of(r | {"corpus": key[0]})].add(r["id"])
    return dict(sorted(out.items()))


def hop_table(loaded: Generation) -> list[dict]:
    """generation_hops.csv: exact match and F1 by hop count on musique."""
    out = []
    for key in sorted(k for k in loaded.runs if k[0] == HOP_CORPUS):
        never = set(loaded.unanswered.get(key, {}))
        for kind, ids in hop_groups(loaded, key).items():
            cell = scores(repeats_of(loaded, key), ids, never)
            out.append({"corpus": key[0], "arm": key[1], "questions": kind,
                        **{k: cell[k] for k in ("n", "em", "em_low", "em_high", "f1")}})
    return out


def main() -> None:
    loaded = load_generation()
    if not loaded.runs:
        print("no generation rows yet")
        return
    tables = {"generation_pairs.csv": answer_pairs(loaded),
              "generation_evidence.csv": evidence_table(loaded),
              "generation_hops.csv": hop_table(loaded)}
    for name, rows in tables.items():
        print(write_csv(OUT / name, rows) if rows else f"{name}: no rows to write")


if __name__ == "__main__":
    main()

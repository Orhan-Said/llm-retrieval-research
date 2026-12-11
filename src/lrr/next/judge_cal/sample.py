"""Draws the calibration sample and builds a grading sheet with its key.

    python -m lrr.next.judge_cal.sample [--limit N] [--new-sheet]
    python -m lrr.next.judge_cal.sample --retest-of SHEET --grader g1

The first sheet holds two parts. The paired part is a census: every answer, in the
arms two or more judge models scored, to the first PAIRED_QUESTIONS answerable
questions of the balanced order (the second judge's --limit). The wide part draws
WIDE_PER_CELL answers per other arm and question type with a seeded draw. The retest
sheet shows RETEST_CARDS cards of a graded first sheet again under new ids and in a new
order, and is refused until RETEST_MIN_HOURS have passed since that sheet's grades were
ingested, and until every answer of that sheet has a label.

A graded sheet is never rewritten, and once any first sheet has been graded a new one
is built only with --new-sheet, whatever frame the graded one came from. --limit and a
--cards other than RETEST_CARDS are trial options: they are refused unless
LRR_NEXT_RESULTS points away from the repository's results, and every key row records
them. Until the paid answer and judge runs exist, there is nothing to sample, and the
first sheet says so and writes nothing.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from lrr.corpus import load_questions
from lrr.judge_rows import answerable_ids
from lrr.next import common
from lrr.summary import RAW

from .cards import (
    ANSWER_FIELDS,
    FRAME_FIELDS,
    Card,
    answer_fields,
    build_cards,
    cards_from_page,
    key_rows,
    reissue,
    sheet_id,
)
from .frame import Answer, answer_key, judge_yes, load_frame
from .ingest import GradeError, check_grader
from .settings import (
    CORPUS,
    DEFAULT_GRADER,
    JUDGE_FROM,
    PAIRED_QUESTIONS,
    PRIMARY_JUDGE,
    RETEST_CARDS,
    RETEST_MIN_HOURS,
    SEED,
    SLUG,
    WIDE_PER_CELL,
    settings_record,
)
from .sheet import read_page, render
from .summary import state_of


class SampleError(RuntimeError):
    """A sheet that must not be built now, with the reason."""


def paired_arms(answers: Sequence[Answer]) -> tuple[str, ...]:
    """Arms in which two or more judge models gave a value to some answer."""
    judges: dict[str, set[str]] = {}
    for answer in answers:
        judges.setdefault(answer.arm, set()).update(
            judge for judge, value in answer.judges if value is not None)
    return tuple(sorted(arm for arm, names in judges.items() if len(names) >= 2))


def paired_part(answers: Sequence[Answer], questions: list[dict],
                size: int = PAIRED_QUESTIONS) -> list[Answer]:
    arms = set(paired_arms(answers))
    wanted = answerable_ids(questions, size)
    return [a for a in answers if a.arm in arms and (wanted is None or a.id in wanted)]


def wide_part(answers: Sequence[Answer], skip_arms: tuple[str, ...],
              per_cell: int = WIDE_PER_CELL, seed: int = SEED) -> list[Answer]:
    """Per arm and question type, a seeded draw of `per_cell` answers from the cell's
    answers sorted by question id."""
    cells: dict[tuple[str, str], list[Answer]] = {}
    for answer in answers:
        if answer.arm not in skip_arms:
            cells.setdefault((answer.arm, answer.type), []).append(answer)
    out: list[Answer] = []
    for (arm, type_), cell in sorted(cells.items()):
        ordered = sorted(cell, key=lambda a: a.id)
        out.extend(random.Random(f"{seed}:{arm}:{type_}").sample(
            ordered, min(per_cell, len(ordered))))
    return out


def retest_cards(first: Sequence[Card], first_sheet: str, n: int = RETEST_CARDS,
                 seed: int = SEED) -> list[Card]:
    """A seeded choice of first-sheet cards to show again, still under their old ids."""
    ordered = sorted(first, key=lambda c: c.card)
    return random.Random(f"{seed}:retest:{first_sheet}").sample(ordered, min(n, len(ordered)))


def _graded_dir() -> Path:
    return common.raw_path(SLUG, "graded/x", "").parent


def _is_graded(sheet: str) -> bool:
    return any(_graded_dir().glob(f"{sheet}__*.json"))


def _graded_first_sheets() -> list[tuple[str, str]]:
    """(sheet, frame) of every first sheet some grader's export was ingested for."""
    found = []
    for name in common.raw_names(SLUG, "sheet/"):
        rows = common.read_rows(SLUG, name)
        if rows and rows[0]["kind"] == "first" and _is_graded(rows[0]["sheet"]):
            found.append((rows[0]["sheet"], rows[0]["frame"]))
    return found


def _trial_only(option: str) -> None:
    """A trial option writes only to a scratch folder, so that a trial sheet cannot sit
    among the results and pass for the real one."""
    if common.RAW_NEXT.is_relative_to(common.REPO_RESULTS):
        raise SampleError(f"{option} is a trial option: set {common.RESULTS_ENV} to a "
                          "scratch folder to use it")


def _disagreements(answers: Sequence[Answer]) -> int:
    """Parsed answers where the primary judge and exact match disagree. Drawing a sheet
    prints the count, before any grading."""
    count = 0
    for answer in answers:
        value = dict(answer.judges).get(PRIMARY_JUDGE)
        if answer.seen == "answer" and value is not None:
            count += judge_yes(value, JUDGE_FROM) != (answer.em == 1.0)
    return count


def _write_sheet(cards: list[Card], kind: str, rows: list[dict], sheet: str) -> Path:
    common.write_rows(SLUG, f"sheet/{sheet}__key", rows)
    return common.write_file(SLUG, f"sheet/{sheet}.html", render(sheet, cards, kind))


def build_first(generation_dir: Path, judge_dir: Path, questions: list[dict], limit: int = 0,
                new_sheet: bool = False, base: dict | None = None) -> dict | None:
    """Draw the sample and write the first sheet and its key; None when there is no
    judged answer to draw from. `limit` keeps the first N answerable questions of the
    balanced order, for a small trial."""
    stamp = base if base is not None else common.run_base()
    if limit:
        _trial_only("--limit")
    frame = load_frame(generation_dir, judge_dir, questions)
    if not frame.answers:
        return None
    kept = answerable_ids(questions, limit)
    answers = [a for a in frame.answers if kept is None or a.id in kept]
    paired = paired_part(answers, questions)
    arms = paired_arms(answers)
    wide = wide_part(answers, arms)
    cards = build_cards([*paired, *wide], frame.digest, "first")
    sheet = sheet_id(cards, "first")
    if _is_graded(sheet):
        raise SampleError(f"sheet {sheet} is already graded, and a graded sheet is never "
                          "rewritten; change the rubric or the frame for a new one")
    graded = _graded_first_sheets()
    if graded and not new_sheet:
        old, old_frame = graded[0]
        raise SampleError(f"sheet {old} of frame {old_frame} is already graded (this "
                          f"frame is {frame.digest}); pass --new-sheet to build another")
    parts = {answer_key(a): "paired" for a in paired} | {answer_key(a): "wide" for a in wide}
    fields = {answer_key(a): answer_fields(a) for a in [*paired, *wide]}
    sizes = (len(frame.answers), frame.error_rows, frame.unjudged)
    counts: dict[str, object] = dict(zip(FRAME_FIELDS, sizes, strict=True))
    rows = key_rows(cards, parts, fields, sheet, frame.digest, "first", None, stamp,
                    settings_record(limit), counts)
    path = _write_sheet(cards, "first", rows, sheet)

    def distinct(part: list[Answer]) -> int:
        return len({(a.id, a.shown.strip()) for a in part})

    return {"sheet": sheet, "path": path, "frame": frame.digest, **counts,
            "cards": len(cards), "key_rows": len(rows), "paired_arms": arms,
            "paired_answers": len(paired), "paired_distinct": distinct(paired),
            "wide_answers": len(wide), "wide_distinct": distinct(wide),
            "disagreements": _disagreements([*paired, *wide])}


def build_retest(sheet: str, grader: str, now: datetime | None = None,
                 base: dict | None = None, n: int = RETEST_CARDS) -> dict:
    """The retest sheet of a first sheet this grader has graded in full, built only
    after the delay."""
    stamp = base if base is not None else common.run_base()
    if n != RETEST_CARDS:
        _trial_only("--cards")
    try:
        check_grader(grader)
    except GradeError as error:
        raise SampleError(str(error)) from error
    key = common.read_rows(SLUG, f"sheet/{sheet}__key")
    if not key or key[0]["kind"] != "first":
        raise SampleError(f"sheet {sheet} is not a first sheet here; a retest is built "
                          "from a first sheet")
    grades = common.read_rows(SLUG, f"grades__{sheet}__{grader}")
    if not grades:
        raise SampleError("no grades of this sheet for this grader: ingest the first "
                          "sheet's export before building its retest")
    if state_of(key, grades) != "complete":
        raise SampleError("the first sheet is not graded in full: ingest an export with "
                          "every answer graded before building its retest")
    newest = max(datetime.fromisoformat(row["at"]) for row in grades)
    gap = ((now or datetime.now(UTC)) - newest).total_seconds() / 3600
    if gap < RETEST_MIN_HOURS:
        raise SampleError(f"the retest waits until {RETEST_MIN_HOURS} hours have passed "
                          f"since the grades were ingested; {gap:.1f} have")
    page = read_page(common.raw_path(SLUG, f"sheet/{sheet}", ".html").read_text("utf-8"))
    frame = key[0]["frame"]
    fresh = reissue(retest_cards(cards_from_page(page, key), sheet, n), frame, "retest")
    retest = sheet_id(fresh, "retest")
    by_answer = {row["answer"]: row for row in key}
    fields = {k: {f: row[f] for f in ANSWER_FIELDS} for k, row in by_answer.items()}
    parts = {k: row["part"] for k, row in by_answer.items()}
    extra = {**{f: key[0][f] for f in FRAME_FIELDS}, "retest_gap_hours": round(gap, 2)}
    record = settings_record(key[0]["settings"]["LIMIT"], n)
    rows = key_rows(fresh, parts, fields, retest, frame, "retest", sheet, stamp, record, extra)
    path = _write_sheet(fresh, "retest", rows, retest)
    return {"sheet": retest, "path": path, "cards": len(fresh), "key_rows": len(rows),
            "retest_gap_hours": round(gap, 2)}


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the sample and build a sheet.")
    parser.add_argument("--limit", type=int, default=0,
                        help="first N answerable questions of the balanced order (trial)")
    parser.add_argument("--new-sheet", action="store_true")
    parser.add_argument("--retest-of", metavar="SHEET")
    parser.add_argument("--grader", default=DEFAULT_GRADER)
    parser.add_argument("--cards", type=int, default=RETEST_CARDS, help="retest cards")
    parser.add_argument("--generation-dir", type=Path, default=RAW / "generation")
    parser.add_argument("--judge-dir", type=Path, default=RAW / "judge")
    args = parser.parse_args(argv)
    try:
        if args.retest_of:
            done = build_retest(args.retest_of, args.grader, now, n=args.cards)
            print(f"retest sheet {done['sheet']}: {done['cards']} cards, {done['key_rows']} "
                  f"answer rows, {done['retest_gap_hours']} hours after the ingest; "
                  f"{done['path']}")
            return 0
        built = build_first(args.generation_dir, args.judge_dir, load_questions(CORPUS),
                            args.limit, args.new_sheet)
    except SampleError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    if built is None:
        print(f"no judged answers of {CORPUS} repeat 0 under {args.judge_dir}: the paid "
              "answer and judge runs have not happened, so no sheet was written")
        return 0
    print(f"frame {built['frame']}: {built['frame_rows']} answers; left out: "
          f"{built['frame_error_rows']} failed, {built['frame_unjudged']} without a judge value")
    print(f"paired part: {built['paired_answers']} answers, {built['paired_distinct']} "
          f"distinct texts, arms {' '.join(built['paired_arms']) or 'none'}; wide part: "
          f"{built['wide_answers']} answers, {built['wide_distinct']} distinct texts; "
          f"{PRIMARY_JUDGE} and exact match disagree on {built['disagreements']} parsed "
          "answers")
    print(f"sheet {built['sheet']}: {built['cards']} cards, {built['key_rows']} answer rows; "
          f"{built['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

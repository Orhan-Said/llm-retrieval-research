"""The summary tables of the judge calibration.

    python -m lrr.next.judge_cal.summary

Writes results/summary/next_judge_cal__status.csv, one row per sheet and grader, and
__agreement, __confusion and __contrast for the reported first sheet: every grader
who has graded every answer of it, and their complete retests of it. Until a sheet
exists the status table holds one row, with every column, that says the calibration
is pending; until a grader is done, only status rows. It removes its own earlier
tables first, so a table from an earlier sheet cannot outlive it, and can be run again
at any time: it reads the keys and grade rows and the judge files, and changes none of
them.

`reported` marks the one first-sheet status row the report reads: the most recently
built first sheet with a complete grader, and among its complete graders the lowest
number. The statistics are of that sheet alone, so a report lookup by grader finds one
row even when a grader has completed an earlier first sheet too. The tables carry the
code version of this summary pass.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from statistics import median

from lrr.next import common
from lrr.summary import RAW

from .contrast import confusion_table, contrast_table
from .frame import Scores, judge_scores
from .ingest import current_judges
from .settings import CORPUS, EQUIVALENCE_MARGIN, KAPPA_THRESHOLD, REPEAT, SLUG
from .tables import agreement_table, retest_rows

TABLES = ("status", "agreement", "confusion", "contrast")
STATUS_COLUMNS = (
    "sheet", "kind", "of_sheet", "frame", "grader", "state", "reported", "answers",
    "distinct_texts", "cards", "questions", "graded", "cannot_judge", "reference_flags",
    "paired_answers", "paired_arms", "paired_questions", "wide_answers", "wide_arms",
    "all_arms", "judges", "unparsed_shown", "not_found_answers", "references_single",
    "references_multi", "references_max_sentences", "frame_rows", "frame_error_rows",
    "frame_unjudged", "frame_unchanged", "em_reproduces", "rubric_sha", "retest_gap_hours",
    "declared_blind", "grading_minutes", "card_seconds_median", "kappa_threshold",
    "equivalence_margin", "code", "commit")
# Columns that count something; before any sheet they are 0, every other one empty.
COUNT_COLUMNS = (
    "answers", "distinct_texts", "cards", "questions", "graded", "cannot_judge",
    "reference_flags", "paired_answers", "paired_arms", "paired_questions", "wide_answers",
    "wide_arms", "all_arms", "unparsed_shown", "not_found_answers", "references_single",
    "references_multi", "references_max_sentences", "frame_rows", "frame_error_rows",
    "frame_unjudged", "frame_unchanged", "em_reproduces")


def load_keys() -> dict[str, list[dict]]:
    names = [n for n in common.raw_names(SLUG, "sheet/") if n.endswith("__key")]
    return {n.removeprefix("sheet/").removesuffix("__key"): common.read_rows(SLUG, n)
            for n in names}


def load_grades() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for name in common.raw_names(SLUG, "grades__"):
        _, sheet, grader = name.split("__")
        out[sheet, grader] = common.read_rows(SLUG, name)
    return out


def state_of(key: Sequence[dict], grades: Sequence[dict]) -> str:
    graded = sum(r["label"] is not None for r in grades)
    if graded and graded == len(key) == len(grades):
        return "complete"
    return "partial" if graded else "pending"


def _questions(rows: Sequence[dict]) -> dict[str, int]:
    return {r["id"]: r["reference_sentences"] for r in rows}


def _counts(key: Sequence[dict], judges_now: Scores) -> dict:
    """What a status row says about a sheet, whoever graded it."""
    sentences = _questions(key)
    paired = [r for r in key if r["part"] == "paired"]
    wide = [r for r in key if r["part"] == "wide"]
    judges = sorted({j for r in key for j, v in r["judges"].items() if v is not None})
    unchanged = sum(current_judges(r, judges_now) == r["judges"] for r in key)
    return {"answers": len(key), "distinct_texts": len({r["item"] for r in key}),
            "cards": len({r["card"] for r in key}), "questions": len(sentences),
            "paired_answers": len(paired), "paired_arms": len({r["arm"] for r in paired}),
            "paired_questions": len({r["id"] for r in paired}), "wide_answers": len(wide),
            "wide_arms": len({r["arm"] for r in wide}),
            "all_arms": len({r["arm"] for r in key}), "judges": "|".join(judges),
            "unparsed_shown": sum(r["seen"] == "reply" for r in key),
            "not_found_answers": sum(r["abstained"] == 1.0 for r in key),
            "references_single": sum(n == 1 for n in sentences.values()),
            "references_multi": sum(n > 1 for n in sentences.values()),
            "references_max_sentences": max(sentences.values()),
            "frame_rows": key[0]["frame_rows"], "frame_error_rows": key[0]["frame_error_rows"],
            "frame_unjudged": key[0]["frame_unjudged"], "frame_unchanged": unchanged,
            "em_reproduces": sum(r["em"] == r["em_now"] for r in key),
            "rubric_sha": key[0]["rubric_sha"],
            "retest_gap_hours": key[0].get("retest_gap_hours")}


def _graded(grades: Sequence[dict]) -> dict:
    if not grades:
        return {"graded": 0, "cannot_judge": 0, "reference_flags": 0, "declared_blind": None,
                "grading_minutes": None, "card_seconds_median": None}
    seconds = {r["card"]: r["card_seconds"] for r in grades if r["card_seconds"] is not None}
    return {"graded": sum(r["label"] is not None for r in grades),
            "cannot_judge": sum(r["label"] == "cannot_judge" for r in grades),
            "reference_flags": len({r["card"] for r in grades if r["reference_flag"]}),
            "declared_blind": grades[0]["declared_blind"],
            "grading_minutes": round(sum(seconds.values()) / 60, 2) if seconds else None,
            "card_seconds_median": median(seconds.values()) if seconds else None}


def _number(grader: str) -> int:
    return int(grader.removeprefix("g"))


def reported_row(status: Sequence[dict], built_at: dict[str, str]) -> tuple[str, str] | None:
    """(sheet, grader) of the row the report reads, or None before any grader is done."""
    done = [r for r in status if r["kind"] == "first" and r["state"] == "complete"]
    if not done:
        return None
    newest = max(done, key=lambda r: (datetime.fromisoformat(built_at[r["sheet"]]), r["sheet"]))
    graders = [r["grader"] for r in done if r["sheet"] == newest["sheet"]]
    return newest["sheet"], min(graders, key=_number)


def status_table(keys: dict[str, list[dict]], grades: dict[tuple[str, str], list[dict]],
                 judges_now: Scores, base: dict) -> list[dict]:
    rows = []
    for sheet, key in sorted(keys.items()):
        graders = sorted((g for s, g in grades if s == sheet), key=_number) or [None]
        counts = _counts(key, judges_now)
        for grader in graders:
            mine = grades.get((sheet, grader), []) if grader else []
            rows.append({"sheet": sheet, "kind": key[0]["kind"], "of_sheet": key[0]["of_sheet"],
                         "frame": key[0]["frame"], "grader": grader,
                         "state": state_of(key, mine), "reported": False, **counts,
                         **_graded(mine), "kappa_threshold": KAPPA_THRESHOLD,
                         "equivalence_margin": EQUIVALENCE_MARGIN})
    chosen = reported_row(rows, {sheet: key[0]["at"] for sheet, key in keys.items()})
    stamp = {"code": base["code"], "commit": base["commit"]}
    return [{k: ({**r, "reported": (r["sheet"], r["grader"]) == chosen, **stamp})[k]
             for k in STATUS_COLUMNS} for r in rows]


def pending_row(base: dict) -> dict:
    """The one status row before any sheet exists: the calibration is pending. It has
    every status column, so the table's columns are the same before and after."""
    known = {"kind": "first", "state": "pending", "reported": False,
             "kappa_threshold": KAPPA_THRESHOLD, "equivalence_margin": EQUIVALENCE_MARGIN,
             "code": base["code"], "commit": base["commit"]}
    return {k: known.get(k, 0 if k in COUNT_COLUMNS else None) for k in STATUS_COLUMNS}


def statistics(keys: dict[str, list[dict]], grades: dict[tuple[str, str], list[dict]],
               status: Sequence[dict], base: dict) -> dict[str, list[dict]]:
    """The agreement, confusion and contrast rows of the reported first sheet: every
    complete grader of it, and their complete retests of it."""
    out: dict[str, list[dict]] = {"agreement": [], "confusion": [], "contrast": []}
    reported = {r["sheet"] for r in status if r["reported"]}
    complete = {(r["sheet"], r["grader"]) for r in status if r["state"] == "complete"}
    stamp = {"code": base["code"], "commit": base["commit"]}
    for sheet, grader in sorted(complete):
        rows, key = grades[sheet, grader], keys[sheet]
        if key[0]["kind"] == "first" and sheet in reported:
            out["agreement"] += agreement_table(rows, sheet, grader)
            out["confusion"] += confusion_table(rows, sheet, grader)
            out["contrast"] += contrast_table(rows, sheet, grader)
        elif key[0]["of_sheet"] in reported and (key[0]["of_sheet"], grader) in complete:
            out["agreement"] += retest_rows(grades[key[0]["of_sheet"], grader], rows, sheet,
                                            grader)
    return {name: [r | stamp for r in rows] for name, rows in out.items()}


def run(judge_dir: Path = RAW / "judge", base: dict | None = None) -> dict[str, list[dict]]:
    stamp = base if base is not None else common.run_base()
    common.remove_tables(SLUG)
    keys, grades = load_keys(), load_grades()
    if not keys:
        print("no sheet yet: the status table says the calibration is pending")
        tables = {"status": [pending_row(stamp)], "agreement": [], "confusion": [],
                  "contrast": []}
    else:
        status = status_table(keys, grades, judge_scores(judge_dir, CORPUS, REPEAT), stamp)
        tables = {"status": status, **statistics(keys, grades, status, stamp)}
    for name in TABLES:
        path = common.write_table(SLUG, name, tables[name])
        print(f"{name}: {len(tables[name])} rows{f' in {path}' if path else ''}")
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the calibration tables.")
    parser.add_argument("--judge-dir", type=Path, default=RAW / "judge")
    args = parser.parse_args(argv)
    run(args.judge_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

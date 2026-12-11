"""Reads a grader's exported file, checks it against the sheet's key, and writes the
grade rows.

    python -m lrr.next.judge_cal.ingest --graded FILE --grader g1 [--replace]

The export may hold exactly the keys the sheet writes and nothing else. A key the
ingest does not know stops it with a message that names only where it was found,
never the key or its value, since either could be a name. The grader is a label such
as g1. The repository keeps a normalised copy of the export (sorted keys, whitelisted
fields), not the downloaded file, and one grade row per key row with the label joined
to it. The rows' `at` is the moment of the ingest, the only time recorded, and the
retest delay counts from it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from lrr.next import common
from lrr.store import read_rows
from lrr.summary import RAW

from .frame import Scores, judge_scores
from .settings import GRADER_PATTERN, LABELS, MAX_SECONDS, SLUG

SCHEMA = "lrr.judge_cal.export/1"
TOP_KEYS = frozenset({"schema", "sheet", "declared_blind", "grades", "cards"})
CARD_KEYS = frozenset({"seconds", "reference_flag"})
SHEET_ID = re.compile(r"s[0-9a-f]{12}")
RESTAMPED = ("commit", "code", "at", "load1")


class GradeError(ValueError):
    """An export or grader label that cannot be taken; the message never echoes it."""


def check_grader(label: str) -> str:
    if not GRADER_PATTERN.fullmatch(label):
        raise GradeError("a grader label is the letter g and a number from 1 to 99, "
                         "never a name")
    return label


def _keys(value: object, allowed: frozenset[str], where: str) -> dict:
    if not isinstance(value, dict):
        raise GradeError(f"{where} is not an object")
    if set(value) - allowed:
        raise GradeError(f"unknown key {where}")
    if allowed - set(value):
        raise GradeError(f"missing key {where}")
    return value


def sheet_of(export: object) -> str:
    """The sheet id an export names, checked before it is used in a path."""
    data = _keys(export, TOP_KEYS, "at the top level")
    if not isinstance(data["sheet"], str) or not SHEET_ID.fullmatch(data["sheet"]):
        raise GradeError("the sheet id is not one this study writes")
    return data["sheet"]


def validate(export: object, key: list[dict]) -> dict:
    """The normalised export: only whitelisted keys, every id in the key."""
    data = _keys(export, TOP_KEYS, "at the top level")
    if data["schema"] != SCHEMA:
        raise GradeError("wrong schema: this is not an export of a judge_cal sheet")
    if not key or data["sheet"] != key[0]["sheet"]:
        raise GradeError("the sheet has no key file here")
    if not isinstance(data["declared_blind"], bool):
        raise GradeError("declared_blind is not true or false")
    items, cards = {row["item"] for row in key}, {row["card"] for row in key}
    grades = data["grades"]
    if not isinstance(grades, dict):
        raise GradeError("grades is not an object")
    for item, label in grades.items():
        if item not in items:
            raise GradeError("an item id that is not in the key")
        if label not in LABELS:
            raise GradeError("a grade label that is not full, partial, wrong or cannot_judge")
    entries = data["cards"]
    if not isinstance(entries, dict):
        raise GradeError("cards is not an object")
    for card, entry in entries.items():
        if card not in cards:
            raise GradeError("a card id that is not in the key")
        _keys(entry, CARD_KEYS, "in a card entry")
        seconds = entry["seconds"]
        if isinstance(seconds, bool) or not isinstance(seconds, int) or not (
                0 <= seconds <= MAX_SECONDS):
            raise GradeError(f"seconds is not a whole number from 0 to {MAX_SECONDS}")
        if not isinstance(entry["reference_flag"], bool):
            raise GradeError("reference_flag is not true or false")
    return {"cards": {card: {"reference_flag": entries[card]["reference_flag"],
                             "seconds": entries[card]["seconds"]} for card in sorted(entries)},
            "declared_blind": data["declared_blind"],
            "grades": {item: grades[item] for item in sorted(grades)},
            "schema": SCHEMA, "sheet": data["sheet"]}


def current_judges(row: dict, judges_now: Scores) -> dict[str, float | None]:
    """Every judge's merged score for the key row's answer as the judge files say now,
    over the judges in the snapshot and in the files."""
    now = judges_now.get((row["arm"], row["id"]), {})
    return {judge: now.get(judge) for judge in sorted({*row["judges"], *now})}


def grade_rows(export: dict, key: list[dict], grader: str, judges_now: Scores,
               base: dict) -> list[dict]:
    """One row per key row: the label of its item, its card's flag and seconds, and
    whether the judge files and exact match still say what the key recorded."""
    rows = []
    for row in key:
        card = export["cards"].get(row["card"], {})
        current = current_judges(row, judges_now)
        rows.append({**{k: v for k, v in row.items() if k not in RESTAMPED},
                     "grader": grader, "label": export["grades"].get(row["item"]),
                     "reference_flag": card.get("reference_flag", False),
                     "card_seconds": card.get("seconds"),
                     "declared_blind": export["declared_blind"], "judges_now": current,
                     "frame_unchanged": current == row["judges"],
                     "em_reproduces": row["em"] == row["em_now"], **base})
    return rows


def ingest(path: Path, grader: str, judge_dir: Path = RAW / "judge", replace: bool = False,
           base: dict | None = None) -> Path:
    """Check the export at `path` and write the normalised copy and the grade rows;
    either refuses to overwrite an earlier ingest unless `replace`."""
    stamp = base if base is not None else common.run_base()
    check_grader(grader)
    export = json.loads(path.read_text(encoding="utf-8"))
    sheet = sheet_of(export)
    key = common.read_rows(SLUG, f"sheet/{sheet}__key")
    normal = validate(export, key)
    kept = common.raw_path(SLUG, f"graded/{sheet}__{grader}", ".json")
    rows_name = f"grades__{sheet}__{grader}"
    for target in (kept, common.raw_path(SLUG, rows_name)):
        if target.exists() and not replace:
            raise FileExistsError(f"{target} exists; pass --replace to ingest again")
    rows = grade_rows(normal, key, grader, judge_scores(judge_dir, key[0]["corpus"],
                                                        key[0]["repeat"]), stamp)
    text = json.dumps(normal, sort_keys=True, indent=1, ensure_ascii=False) + "\n"
    common.write_file(SLUG, f"graded/{sheet}__{grader}.json", text, replace=True)
    return common.write_rows(SLUG, rows_name, rows, replace=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a grader's exported file.")
    parser.add_argument("--graded", type=Path, required=True, help="the exported JSON file")
    parser.add_argument("--grader", required=True, help="a label such as g1, never a name")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--judge-dir", type=Path, default=RAW / "judge")
    args = parser.parse_args(argv)
    try:
        out = ingest(args.graded, args.grader, args.judge_dir, args.replace)
    except GradeError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    rows = read_rows(out)
    graded = sum(row["label"] is not None for row in rows)
    print(f"ingested {graded} of {len(rows)} answer rows for {args.grader}: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

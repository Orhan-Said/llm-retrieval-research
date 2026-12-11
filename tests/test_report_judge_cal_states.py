"""The page and the README block in each state of the judge calibration.

Each test builds from the results on disk with the four judge_cal tables swapped for the
ones under tests/fixtures/judge_cal_report/. Those are made-up tables that
lrr.next.judge_cal.summary wrote from toy grades on the real vault question ids, trimmed
to the rows the report reads (primary and with_unparsed agreement rows, confusion counts
over all answers). "pending" is the committed status row before anyone graded,
"first_sheet" a complete first sheet with no retest, "retest" the same with a complete
retest, and "partial" a first sheet graded in part.
"""

import html
import re
from pathlib import Path

import pytest

from lrr.report import build as report
from lrr.report import readme
from lrr.report.data import code_versions, read_table, unstamped

FIXTURES = Path(__file__).parent / "fixtures" / "judge_cal_report"
TABLES = tuple(f"next_judge_cal__{name}" for name in ("status", "agreement", "confusion",
                                                       "contrast"))
PENDING = {
    "summary": "No person has graded these answers yet.",
    "ragas": ("A model graded these answers, and no person has graded them yet. The "
              "judge-calibration follow-up prepares that check."),
    "limits": ("A model, gpt-5.4-nano, graded the Ragas metrics, and no person has graded "
               "any of those answers yet."),
    "next": "Have a person grade the judge calibration sample.",
}
GRADED = {
    "summary": ("One person graded whether each of a sample of 252 of the small vault's "
                "answers is correct. No person graded faithfulness or the other Ragas metrics."),
    "ragas": ("so no model grades its own family. One person graded whether each of a sample "
              "of 252 of the small vault's answers is correct, and no person graded "
              "faithfulness or the other metrics."),
    "limits": ("A model, gpt-5.4-nano, graded the Ragas metrics. One person graded whether "
               "each of a sample of 252 of the small vault's answers is correct, and the "
               "follow-up on the judge against a person compares those grades with the judges' "
               "scores. No person graded faithfulness or the other metrics."),
    "box": ("The sheet has a box by which the grader declares that they had not looked at any "
            "judge score or exact-match score for a single answer before grading, and the "
            "grader ticked it."),
    "box_limit": ("That the grader had not looked at any judge score or exact-match score for "
                  "a single answer before grading rests only on the box the grader ticked on "
                  "the sheet."),
}
README_EXCEPT = ("One line follows for each follow-up that has a result, except the judge "
                 "against a person. Only the report gives that result, and the Judge line "
                 "above links to it.")
RETEST_OPEN = {
    "next_item": "Have the person who graded the judge calibration sample grade its retest.",
    "next_said": ("A person has graded the sample, and the follow-up on the judge against a "
                  "person gives each judge's agreement with that person. The retest is still "
                  "open."),
    "part": ("The grading of this sheet is complete. The retest is still open. The design has "
             "the same person grade a retest sheet of 30 cards, about 15 to 25 minutes, at "
             "least 12 hours after the package read in the first grades. No second grader has "
             "taken part, so the report has no agreement between two people."),
}


@pytest.fixture(scope="module")
def on_disk() -> dict:
    data = report.load()
    if not (data["retrieval"] and data["bench_vectors"] and data["generation"]
            and data["judge_agreement"]):
        pytest.skip("no results on disk yet")
    return data


def swapped(on_disk: dict, state: str, status: list[dict] | None = None) -> dict:
    """The results on disk with the judge_cal tables of one fixture state."""
    data = {k: v for k, v in on_disk.items() if k not in TABLES}
    for name in TABLES:
        rows = read_table(FIXTURES / state / f"{name}.csv")
        if rows:
            data[name] = rows
    if status is not None:
        data["next_judge_cal__status"] = status
    data["next_tables"] = sorted({*on_disk["next_tables"], *TABLES} & set(data))
    data["code_versions"] = code_versions(data)
    data["unstamped"] = unstamped(data)
    return data


def text(page: str) -> str:
    """The page's words with tags removed, so a sentence with a link reads as one string."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", page)))


def test_the_pending_wording_stands_while_nobody_has_graded(on_disk):
    data = swapped(on_disk, "pending")
    assert [(r["state"], r["graded"]) for r in data["next_judge_cal__status"]] == [
        ("pending", 0)]
    page = text(report.build(data))
    for sentence in PENDING.values():
        assert page.count(sentence) == 1, sentence
    assert "One person graded whether" not in page
    assert "The retest is still open." not in page
    block = readme.results_block(data)
    assert "No person has graded the answers yet." in block
    assert "One line follows for each follow-up that has a result. The report's" in block
    assert "That the grader saw no score before grading rests on the grader's own" in page


def test_a_complete_first_sheet_builds_and_names_the_retest_as_open(on_disk):
    data = swapped(on_disk, "first_sheet")
    page = text(report.build(data))
    for sentence in (*GRADED.values(), *RETEST_OPEN.values()):
        assert page.count(sentence) == 1, sentence
    for sentence in PENDING.values():
        assert sentence not in page
    assert ("The retest sheet showed" not in page
            and "Shown the same answer texts again" not in page)
    block = readme.results_block(data)
    assert ("One person graded whether each of a sample of 252 of the small vault's answers is "
            "correct, and no person graded faithfulness. The report compares the person's "
            "grades with the judges' scores under [the judge against a person]"
            "(https://orhan-said.github.io/llm-retrieval-research/#followup-judge_cal).") in block
    assert README_EXCEPT in block
    assert "No person has graded the answers yet." not in block
    assert "That the grader saw no score before grading" not in page


def test_a_complete_retest_builds_and_reports_the_texts_it_showed(on_disk):
    data = swapped(on_disk, "retest")
    page = text(report.build(data))
    for sentence in GRADED.values():
        assert page.count(sentence) == 1, sentence
    assert "The retest is still open." not in page
    assert RETEST_OPEN["next_item"] not in page
    assert ("Shown the same answer texts again, the person gave the same verdict on a share "
            "of 0.917. Measured The retest sheet showed 53 answer texts again. The share covers "
            "50 of them, with each question weighted equally. It leaves out the other 3, which "
            "the person graded cannot judge in one sitting or both.") in page
    assert ("The status of the first sheets, one row per sheet and grader. The file "
            "next_judge_cal__status.csv also holds the rows of the retest sheets.") in page


def test_a_partly_graded_sheet_stops_the_build_and_says_why(on_disk):
    data = swapped(on_disk, "partial")
    assert [(r["state"], r["graded"], r["answers"]) for r in data["next_judge_cal__status"]] == [
        ("partial", 181, 252)]
    with pytest.raises(AssertionError, match="A partly graded sheet has no reportable result"):
        report.build(data)
    with pytest.raises(AssertionError, match="A partly graded sheet has no reportable result"):
        readme.results_block(data)


def test_a_second_grader_stops_the_sentences_that_name_one_person(on_disk):
    first = read_table(FIXTURES / "first_sheet" / "next_judge_cal__status.csv")
    second = {**first[0], "grader": "g2", "state": "partial", "reported": False, "graded": 10}
    data = swapped(on_disk, "first_sheet", status=[*first, second])
    with pytest.raises(AssertionError, match="a second grader needs new wording"):
        report.build(data)
    with pytest.raises(AssertionError, match="a second grader needs new wording"):
        readme.results_block(data)


def test_a_box_left_unticked_is_said_once_and_not_contradicted(on_disk):
    first = read_table(FIXTURES / "first_sheet" / "next_judge_cal__status.csv")
    data = swapped(on_disk, "first_sheet", status=[{**first[0], "declared_blind": False}])
    page = text(report.build(data))
    assert ("The sheet has a box by which the grader declares that they had not looked at any "
            "judge score or exact-match score for a single answer before grading, and the "
            "grader did not tick it.") in page
    assert ("The grader did not tick the box on the sheet by which a grader declares not "
            "having looked at any judge score or exact-match score for a single answer before "
            "grading, so nothing on record says that the grading was blind to those scores.") in page
    assert GRADED["box"] not in page and GRADED["box_limit"] not in page
    assert "rests on the grader's own declaration" not in page


def test_a_retest_that_is_not_complete_cannot_sit_beside_its_agreement_row(on_disk):
    status = read_table(FIXTURES / "retest" / "next_judge_cal__status.csv")
    broken = [{**r, "state": "partial", "graded": 40} if r["kind"] == "retest" else r
              for r in status]
    data = swapped(on_disk, "retest", status=broken)
    with pytest.raises(AssertionError, match="has not completed a retest of this sheet"):
        report.build(data)

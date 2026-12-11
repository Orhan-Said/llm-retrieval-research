"""What the sampler refuses: rewriting a sheet that has been graded, a trial-sized
sheet among the repository's results, a retest of a sheet that is not a complete first
sheet, and a new first sheet when any first sheet has been graded, whatever frame it
came from. And what a key row records of the options it was built with."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from next_judge_cal_toy import CORPUS, QUESTIONS, V1, generation_row, write_jsonl, write_toy

from lrr.next import common
from lrr.next.judge_cal import frame as fr
from lrr.next.judge_cal import sample as sp
from lrr.next.judge_cal import settings

BASE = {**V1, "at": "2026-12-09T10:00:00+00:00", "load1": 0.5}
GRADED_AT = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
LATER = GRADED_AT + timedelta(hours=13)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "out" / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "out" / "summary")
    monkeypatch.setattr(common, "REPO_RESULTS", tmp_path / "repository" / "results")
    return write_toy(tmp_path)


def first(toy, limit=5, **options):
    built = sp.build_first(*toy, QUESTIONS, limit=limit, base=BASE, **options)
    assert built is not None
    return built["sheet"]


def key_of(sheet):
    return common.read_rows(settings.SLUG, f"sheet/{sheet}__key")


def write_grades(sheet, label="full", unlabelled=0):
    rows = [{**row, "at": GRADED_AT.isoformat(), "label": label} for row in key_of(sheet)]
    rows = [{**row, "label": None} if i < unlabelled else row for i, row in enumerate(rows)]
    common.write_rows(settings.SLUG, f"grades__{sheet}__g1", rows)
    common.write_file(settings.SLUG, f"graded/{sheet}__g1.json", "{}")


def test_new_sheet_never_rewrites_a_graded_sheet(toy):
    sheet = first(toy)
    write_grades(sheet)
    path = common.raw_path(settings.SLUG, f"sheet/{sheet}__key")
    before = path.read_bytes()
    later = {**BASE, "at": "2026-12-11T10:00:00+00:00"}
    with pytest.raises(sp.SampleError, match=f"{sheet} is already graded"):
        sp.build_first(*toy, QUESTIONS, limit=5, base=later, new_sheet=True)
    assert path.read_bytes() == before


def test_a_graded_sheet_of_another_frame_also_blocks_a_new_first_sheet(toy):
    generation, judge = toy
    old_frame = fr.load_frame(generation, judge, QUESTIONS).digest
    sheet = first(toy)
    write_grades(sheet)
    path = judge / f"{CORPUS}__pa__r0__judge-x.jsonl"
    with path.open("a") as out:
        out.write(json.dumps({"corpus": CORPUS, "arm": "pa", "repeat": 0, "id": "TQ01",
                              "judge": "judge-x", "scores": {"answer_accuracy": 0.5},
                              "errors": {}}) + "\n")
    new_frame = fr.load_frame(generation, judge, QUESTIONS).digest
    assert new_frame != old_frame
    with pytest.raises(sp.SampleError, match=f"frame {old_frame}.*frame is {new_frame}"):
        first(toy)
    assert first(toy, new_sheet=True) != sheet


def test_an_unjudged_arms_generation_file_leaves_the_frame_alone(toy):
    generation, judge = toy
    before = fr.load_frame(generation, judge, QUESTIONS).digest
    write_jsonl(generation / f"{CORPUS}__zz__r0.jsonl",
                [{**generation_row("pa", "TQ01"), "arm": "zz"}])
    assert fr.frame_digest(generation, judge, CORPUS, 0) == before
    assert fr.load_frame(generation, judge, QUESTIONS).digest == before


def test_key_rows_record_the_limit_and_the_retest_size(toy):
    sheet = first(toy)
    assert {json.dumps(row["settings"], sort_keys=True) for row in key_of(sheet)} == {
        json.dumps({"LIMIT": 5, "PAIRED_QUESTIONS": 40, "RETEST_CARDS": 30,
                    "RETEST_MIN_HOURS": 12, "SEED": settings.SEED, "WEIGHTING": "arm_equal",
                    "WIDE_PER_CELL": 3}, sort_keys=True)}
    write_grades(sheet)
    retest = sp.build_retest(sheet, "g1", now=LATER, base=BASE, n=3)["sheet"]
    assert {(row["settings"]["LIMIT"], row["settings"]["RETEST_CARDS"])
            for row in key_of(retest)} == {(5, 3)}


def test_trial_options_are_refused_among_the_repositorys_results(toy, monkeypatch):
    monkeypatch.setattr(common, "REPO_RESULTS", common.RAW_NEXT.parent.parent)
    with pytest.raises(sp.SampleError, match="--limit"):
        first(toy, limit=5)
    assert common.raw_names(settings.SLUG) == []


def test_a_retest_with_fewer_cards_is_refused_among_the_repositorys_results(toy,
                                                                          monkeypatch):
    sheet = first(toy, limit=0)
    write_grades(sheet)
    monkeypatch.setattr(common, "REPO_RESULTS", common.RAW_NEXT.parent.parent)
    with pytest.raises(sp.SampleError, match="--cards"):
        sp.build_retest(sheet, "g1", now=LATER, base=BASE, n=3)


def test_the_retest_needs_a_complete_first_sheet(toy):
    sheet = first(toy)
    write_grades(sheet, unlabelled=1)
    with pytest.raises(sp.SampleError, match="every answer"):
        sp.build_retest(sheet, "g1", now=LATER, base=BASE, n=3)


def test_there_is_no_retest_of_a_retest(toy):
    sheet = first(toy)
    write_grades(sheet)
    retest = sp.build_retest(sheet, "g1", now=LATER, base=BASE, n=3)["sheet"]
    write_grades(retest)
    with pytest.raises(sp.SampleError, match="first sheet"):
        sp.build_retest(retest, "g1", now=LATER + timedelta(hours=13), base=BASE, n=3)

"""The summary of the judge calibration, end to end on made-up rows: sample, a
grader's export, ingest, then the status, agreement, confusion and contrast tables.
On the paired part judge-x reproduces the binary example of the agreement tests."""

import json

import pytest
from next_judge_cal_toy import QUESTIONS, V1, export, write_toy

from lrr.next import common
from lrr.next.judge_cal import ingest as ig
from lrr.next.judge_cal import sample as sp
from lrr.next.judge_cal import settings
from lrr.next.judge_cal import summary as sm

BASE = {**V1, "at": "2026-12-09T10:00:00+00:00", "load1": 0.5}
# judge-x on the paired questions TQ01, TQ04, TQ05, TQ06, TQ08 (the first five of the
# balanced order), arm pa then pb: the rater of the binary example.
SCORES = {("pa", "TQ06", "judge-x"): 1.0, ("pb", "TQ05", "judge-x"): 0.0,
          ("pb", "TQ06", "judge-x"): 0.0, ("pa", "TQ08", "judge-x"): 0.0,
          ("pb", "TQ08", "judge-x"): 0.0}
WRONG = {("pa", "TQ06"), ("pb", "TQ06"), ("pa", "TQ08"), ("pb", "TQ08")}


@pytest.fixture
def made(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "out" / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "out" / "summary")
    generation, judge = write_toy(tmp_path, SCORES)
    built = sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    assert built is not None
    key = common.read_rows(settings.SLUG, f"sheet/{built['sheet']}__key")
    return key, judge, tmp_path


def labels_of(key, changes=None):
    labels = {(r["arm"], r["id"]): ("wrong" if (r["arm"], r["id"]) in WRONG else "full")
              for r in key}
    return labels | (changes or {})


def grade(made, grader="g1", changes=None, only=None):
    key, judge, folder = made
    labels = labels_of(key, changes)
    if only is not None:
        labels = {k: v for k, v in labels.items() if k in only}
    path = folder / f"{grader}.json"
    path.write_text(json.dumps(export(key, labels)))
    ig.ingest(path, grader, judge_dir=judge, base=BASE)


def tables(made):
    return sm.run(made[1], base=BASE)


def one(rows, **match):
    found = [r for r in rows if all(r.get(k) == v for k, v in match.items())]
    assert len(found) == 1, (match, len(found))
    return found[0]


def test_no_sheet_writes_a_pending_status_row(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    out = sm.run(tmp_path / "judge", base=BASE)
    assert [r["state"] for r in out["status"]] == ["pending"]
    assert out["status"][0]["answers"] == 0
    assert "no sheet yet" in capsys.readouterr().out
    assert (tmp_path / "summary" / "next_judge_cal__status.csv").exists()


def test_no_grades_gives_one_pending_row_and_no_other_table(made):
    out = tables(made)
    assert len(out["status"]) == 1
    status = out["status"][0]
    assert (status["state"], status["graded"], status["answers"]) == ("pending", 0, 25)
    assert out["agreement"] == out["confusion"] == out["contrast"] == []
    files = sorted(p.name for p in common.SUMMARY.iterdir())
    assert files == ["next_judge_cal__status.csv"]


def test_half_graded_is_partial_with_no_agreement(made):
    grade(made, only={("pa", "TQ01"), ("pb", "TQ01")})
    out = tables(made)
    status = one(out["status"], grader="g1")
    assert (status["state"], status["graded"]) == ("partial", 2)
    assert out["agreement"] == []


def test_the_primary_row_reproduces_the_binary_example(made):
    grade(made)
    out = tables(made)
    row = one(out["agreement"], rater="judge-x", part="paired", primary=True)
    assert (row["n"], row["distinct_texts"], row["questions"]) == (10, 10, 5)
    assert (row["agree"], row["agree_low"], row["agree_high"], row["agree_method"]) == (
        0.8, 0.375535, 0.963776, "wilson")
    assert row["kappa"] == 0.583333
    assert (row["lenient"], row["strict"], row["lean"], row["lean_p"]) == (1, 1, 0.0, 1.0)
    assert (row["person_yes"], row["rater_yes"]) == (0.6, 0.6)
    assert (row["excluded_cannot_judge"], row["rater_missing"]) == (0, 0)


def test_rows_per_rater_and_part(made):
    grade(made)
    out = tables(made)
    rows = out["agreement"]
    for rater, parts in (("judge-x", ("paired", "wide", "all")), ("judge-y", ("paired",)),
                         ("exact_match", ("paired", "wide", "all"))):
        assert sorted({r["part"] for r in rows if r["rater"] == rater}) == sorted(parts)
        for part in parts:
            mine = [r for r in rows if r["rater"] == rater and r["part"] == part]
            assert len(mine) == (6 if rater == "exact_match" else 10)
            assert sum(r["primary"] for r in mine) == 1
    em = one(rows, rater="exact_match", part="paired", primary=True)
    unparsed = one(rows, rater="exact_match", part="paired", variant="with_unparsed")
    assert (em["n"], unparsed["n"]) == (9, 10)
    every = one(rows, rater="judge-x", part="all", primary=True)
    assert (every["weighting"], every["agree_method"], every["arms"]) == (
        "arm_equal", "cluster_bootstrap", 5)


def test_a_cannot_judge_label_is_excluded_and_counted(made):
    grade(made, changes={("pa", "TQ01"): "cannot_judge"})
    row = one(tables(made)["agreement"], rater="judge-x", part="paired", primary=True)
    assert (row["n"], row["excluded_cannot_judge"]) == (9, 1)


def test_status_counts_and_confusion_groups(made):
    grade(made)
    out = tables(made)
    status = one(out["status"], grader="g1")
    assert status["state"] == "complete" and status["reported"] is True
    assert (status["frame_error_rows"], status["frame_unjudged"]) == (1, 1)
    assert (status["unparsed_shown"], status["references_multi"]) == (1, 1)
    assert (status["references_single"], status["questions"]) == (4, 5)
    assert (status["em_reproduces"], status["frame_unchanged"]) == (24, 25)
    assert (status["paired_answers"], status["wide_answers"]) == (10, 15)
    assert status["judges"] == "judge-x|judge-y"
    assert {r["by"] for r in out["confusion"]} == {"all", "arm", "type"}
    paired = [r for r in out["confusion"] if r["rater"] == "judge-x" and r["part"] == "paired"
              and r["by"] == "all"]
    assert {(r["person_label"], r["rater_label"]): r["count"] for r in paired} == {
        ("correct", "correct"): 5, ("correct", "not_correct"): 1,
        ("not_correct", "correct"): 1, ("not_correct", "not_correct"): 3}


def test_contrasts(made):
    grade(made)
    out = tables(made)
    metrics = {(r["metric"], r["part"], r["rater_a"], r["rater_b"]) for r in out["contrast"]}
    assert ("agree_diff", "paired", "judge-x", "judge-y") in metrics
    assert ("kappa_diff", "paired", "judge-x", "judge-y") in metrics
    assert ("mean_diff", "paired", "judge-x", "person") in metrics
    assert ("sides_with_judge", "paired", "judge-x", "exact_match") in metrics
    mean = one(out["contrast"], metric="mean_diff", part="paired", rater_a="judge-x")
    # judge-x minus the person: 6 and 6 of 10 correct, so the means agree
    assert mean["value"] == 0.0


def test_stale_tables_are_removed_and_one_grader_is_reported(made):
    common.SUMMARY.mkdir(parents=True, exist_ok=True)
    (common.SUMMARY / "next_judge_cal__old_sheet.csv").write_text("stale\n")
    grade(made, "g1")
    grade(made, "g2")
    out = tables(made)
    assert not (common.SUMMARY / "next_judge_cal__old_sheet.csv").exists()
    reported = [r for r in out["status"] if r["reported"]]
    assert [r["grader"] for r in reported] == ["g1"]
    assert {r["grader"] for r in out["agreement"]} == {"g1", "g2"}


def test_a_complete_retest_gives_the_persons_agreement_with_themselves(made):
    from datetime import datetime, timedelta

    key = made[0]
    sheet = key[0]["sheet"]
    grade(made)
    graded_at = datetime.fromisoformat(BASE["at"])
    retest = sp.build_retest(sheet, "g1", now=graded_at + timedelta(hours=13), base=BASE, n=2)
    rows = common.read_rows(settings.SLUG, f"sheet/{retest['sheet']}__key")
    labels = labels_of(key)
    first_item = rows[0]["item"]
    changed = {(r["arm"], r["id"]): "partial" for r in rows if r["item"] == first_item}
    path = made[2] / "retest.json"
    path.write_text(json.dumps(export(rows, labels | changed)))
    ig.ingest(path, "g1", judge_dir=made[1], base=BASE)
    out = tables(made)
    status = one(out["status"], sheet=retest["sheet"])
    assert (status["kind"], status["of_sheet"], status["state"]) == ("retest", sheet,
                                                                     "complete")
    assert status["retest_gap_hours"] == 13.0 and status["reported"] is False
    # The seeded draw shows TQ06 (5 items) and TQ01 (4 items: wa and wc share a
    # text) again. The first of them, wb's answer to TQ06, was full and is now
    # partial: TQ06 agrees on 4 of 5 items, TQ01 on all 4, so 0.9 over the 2 questions.
    assert sorted({r["id"] for r in rows}) == ["TQ01", "TQ06"]
    assert (rows[0]["arm"], rows[0]["id"]) == ("wb", "TQ06")
    binary = one(out["agreement"], rater="retest", variant="primary")
    assert (binary["n"], binary["distinct_texts"], binary["questions"]) == (9, 9, 2)
    assert (binary["part"], binary["agree"], binary["lenient"], binary["strict"]) == (
        "retest", 0.9, 0, 1)
    assert one(out["agreement"], rater="retest", variant="three_level")["agree"] == 0.9

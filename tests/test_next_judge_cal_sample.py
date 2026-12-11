"""Drawing the calibration sample: the paired census, the stratified wide part, the
cards a person grades, the key that maps them back, and the retest sheet."""

from datetime import UTC, datetime, timedelta

import pytest
from next_judge_cal_toy import QUESTIONS, V1, write_toy

from lrr.judge_rows import answerable_ids
from lrr.next import common
from lrr.next.judge_cal import cards as cd
from lrr.next.judge_cal import frame as fr
from lrr.next.judge_cal import sample as sp
from lrr.next.judge_cal import settings

AT = "2026-12-09T10:00:00+00:00"
BASE = {**V1, "at": AT, "load1": 0.5}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "out" / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "out" / "summary")
    return tmp_path


@pytest.fixture
def toy(tmp_path):
    generation, judge = write_toy(tmp_path)
    return generation, judge, fr.load_frame(generation, judge, QUESTIONS)


def test_paired_arms_are_those_two_judges_scored(toy):
    assert sp.paired_arms(toy[2].answers) == ("pa", "pb")


def test_the_paired_part_is_a_census_of_the_first_questions(toy):
    part = sp.paired_part(toy[2].answers, QUESTIONS, size=4)
    wanted = answerable_ids(QUESTIONS, 4)
    assert wanted == {"TQ01", "TQ04", "TQ05", "TQ08"}
    assert len(part) == 8
    assert {(a.arm, a.id) for a in part} == {(arm, q) for arm in ("pa", "pb") for q in wanted}


def test_the_wide_part_draws_per_arm_and_type(toy):
    part = sp.wide_part(toy[2].answers, ("pa", "pb"), per_cell=1)
    cells = [(a.arm, a.type) for a in part]
    assert len(part) == 12 and len(set(cells)) == 12
    assert {a.arm for a in part} == {"wa", "wb", "wc"}
    assert ("wa", "TQ02") not in {(a.arm, a.id) for a in part}
    assert ("wb", "TQ02") not in {(a.arm, a.id) for a in part}
    assert sp.wide_part(toy[2].answers, ("pa", "pb"), per_cell=1) == part
    whole = sp.wide_part(toy[2].answers, ("pa", "pb"), per_cell=3)
    # every cell holds at most two answers, so a per-cell 3 takes them all
    assert len(whole) == 3 * 8 - 2


def test_identical_texts_share_one_item(toy):
    answers = [a for a in toy[2].answers if a.id == "TQ01" and a.arm in ("wa", "wc", "pa")]
    cards = cd.build_cards(answers, toy[2].digest, "first")
    assert len(cards) == 1
    items = {item.text: item.answers for item in cards[0].items}
    assert len(items) == 2
    shared = items["North Office (same)"]
    assert sorted(shared) == sorted(fr.answer_key_of("vault-S", arm, 0, "TQ01")
                                    for arm in ("wa", "wc"))


def test_every_answer_is_in_exactly_one_item_and_the_build_repeats(toy):
    answers = toy[2].answers
    cards = cd.build_cards(answers, toy[2].digest, "first")
    keys = [key for card in cards for item in card.items for key in item.answers]
    assert sorted(keys) == sorted(fr.answer_key(a) for a in answers)
    again = cd.build_cards(answers, toy[2].digest, "first")
    assert cd.sheet_id(cards, "first") == cd.sheet_id(again, "first")
    assert cd.sheet_id(cards, "first").startswith("s")
    assert len({card.qid for card in cards}) == len(cards) == 8


def test_retest_cards_are_reissued_with_new_ids_and_the_same_texts(toy):
    cards = cd.build_cards(toy[2].answers, toy[2].digest, "first")
    picked = sp.retest_cards(cards, "s000000000000", n=3)
    assert len(picked) == 3
    again = cd.reissue(picked, toy[2].digest, "retest")
    for old, new in zip(sorted(picked, key=lambda c: c.qid),
                        sorted(again, key=lambda c: c.qid), strict=True):
        assert new.card != old.card
        assert ({i.text: i.answers for i in new.items}
                == {i.text: i.answers for i in old.items})
        assert not {i.item for i in new.items} & {i.item for i in old.items}


def test_build_first_writes_the_sheet_and_a_key_row_per_answer(toy, results):
    generation, judge, _ = toy
    built = sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    assert built is not None
    key = common.read_rows(settings.SLUG, f"sheet/{built['sheet']}__key")
    # paired: 2 arms by 5 questions; wide: 3 arms by the same 5 questions, all drawn
    assert (built["paired_answers"], built["wide_answers"], len(key)) == (10, 15, 25)
    for row in key:
        for field in ("rubric_sha", "reference_sentences", "gen_commit", "gen_code", "item",
                      "card", "answer", "judges", "em", "em_now", "text_sha", "frame"):
            assert field in row
        assert row["rubric_sha"] == settings.RUBRIC_SHA
        assert (row["code"], row["commit"], row["at"]) == ("aaaa111111", "abc1234", AT)
    assert {row["part"] for row in key if row["arm"] in ("pa", "pb")} == {"paired"}
    html = common.raw_path(settings.SLUG, f"sheet/{built['sheet']}", ".html")
    assert html.exists()
    again = sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    assert again is not None and again["sheet"] == built["sheet"]
    assert common.read_rows(settings.SLUG, f"sheet/{built['sheet']}__key") == key


def test_no_judged_answers_writes_nothing(tmp_path, results):
    assert sp.build_first(tmp_path / "none", tmp_path / "none", QUESTIONS, base=BASE) is None
    assert common.raw_names(settings.SLUG) == []


def test_a_graded_first_sheet_blocks_a_new_one_unless_asked(toy, results):
    generation, judge, _ = toy
    built = sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    assert built is not None
    common.write_file(settings.SLUG, f"graded/{built['sheet']}__g1.json", "{}")
    with pytest.raises(sp.SampleError, match="already graded"):
        sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    other = sp.build_first(generation, judge, QUESTIONS, limit=4, base=BASE, new_sheet=True)
    assert other is not None and other["sheet"] != built["sheet"]


def test_the_retest_waits_for_grades_and_for_the_delay(toy, results):
    generation, judge, _ = toy
    built = sp.build_first(generation, judge, QUESTIONS, limit=5, base=BASE)
    assert built is not None
    sheet = built["sheet"]
    graded_at = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    with pytest.raises(sp.SampleError, match="no grades"):
        sp.build_retest(sheet, "g1", now=graded_at, base=BASE)
    key = common.read_rows(settings.SLUG, f"sheet/{sheet}__key")
    common.write_rows(settings.SLUG, f"grades__{sheet}__g1",
                      [{**row, "at": graded_at.isoformat(), "label": "full"} for row in key])
    with pytest.raises(sp.SampleError, match="12 hours"):
        sp.build_retest(sheet, "g1", now=graded_at + timedelta(hours=11), base=BASE)
    retest = sp.build_retest(sheet, "g1", now=graded_at + timedelta(hours=13), base=BASE,
                             n=3)
    rows = common.read_rows(settings.SLUG, f"sheet/{retest['sheet']}__key")
    assert {row["kind"] for row in rows} == {"retest"}
    assert {row["of_sheet"] for row in rows} == {sheet}
    assert len({row["card"] for row in rows}) == 3
    assert not {row["item"] for row in rows} & {row["item"] for row in key}
    by_answer = {row["answer"]: row for row in key}
    for row in rows:
        assert row["text_sha"] == by_answer[row["answer"]]["text_sha"]
        assert row["part"] == by_answer[row["answer"]]["part"]
    assert retest["retest_gap_hours"] == 13.0


def test_main_without_rows_prints_one_line_and_exits_zero(tmp_path, results, capsys):
    code = sp.main(["--generation-dir", str(tmp_path / "g"), "--judge-dir", str(tmp_path / "j")])
    assert code == 0
    assert capsys.readouterr().out.count("\n") == 1
    assert common.raw_names(settings.SLUG) == []

"""The frame of the judge calibration: which answers can be sampled, the text the
judge graded, the recomputed exact match, and what is left out and why."""

import json

import pytest
from next_judge_cal_toy import QUESTIONS, reply, write_toy

from lrr.corpus import load_questions
from lrr.judge_rows import answerable_ids
from lrr.next.judge_cal import frame as fr
from lrr.next.judge_cal import settings


@pytest.fixture
def toy(tmp_path):
    generation, judge = write_toy(tmp_path)
    return generation, judge, fr.load_frame(generation, judge, QUESTIONS)


def by_key(frame):
    return {(a.arm, a.id): a for a in frame.answers}


def test_reference_sentences_on_one_reference_and_the_question_file():
    assert fr.reference_sentences("Odette Yeboah is mentored by Zoran Hendriksen. Zoran "
                                  "Hendriksen is based at the Grifeil Office.") == 2
    questions = load_questions("vault-S")
    answerable = [q for q in questions if q["answer_kind"] != "none"]
    counts = [fr.reference_sentences(q["reference"]) for q in answerable]
    assert (counts.count(1), counts.count(2), counts.count(3), len(counts)) == (74, 66, 20, 160)
    paired = answerable_ids(questions, 40) or set()
    assert sum(fr.reference_sentences(q["reference"]) > 1
               for q in answerable if q["id"] in paired) == 22


def test_judge_levels_and_the_binary_cut():
    assert [fr.judge_level(s) for s in (0, 0.25, 0.5, 0.75, 1.0)] == [
        "wrong", "wrong", "partial", "full", "full"]
    assert fr.judge_yes(0.75, 0.75) is True
    assert fr.judge_yes(0.5, 0.75) is False


def test_the_frame_leaves_out_unanswerable_failed_and_unjudged_rows(toy):
    _, _, frame = toy
    answers = by_key(frame)
    assert not any(qid == "TQ09" for _, qid in answers)
    assert (frame.error_rows, frame.unjudged) == (1, 1)
    assert ("wa", "TQ02") not in answers and ("wb", "TQ02") not in answers
    # 5 arms by 8 answerable questions, less the failed and the unjudged row.
    assert len(frame.answers) == 38
    assert sorted({a.arm for a in frame.answers}) == ["pa", "pb", "wa", "wb", "wc"]
    assert frame.digest.startswith("f") and len(frame.digest) == 13


def test_a_reply_with_no_answer_line_is_shown_whole(toy):
    _, _, frame = toy
    answer = by_key(frame)["pb", "TQ04"]
    assert (answer.seen, answer.shown, answer.em) == ("reply", reply("pb", "TQ04"), 0.0)
    parsed = by_key(frame)["pa", "TQ01"]
    assert (parsed.seen, parsed.shown, parsed.em, parsed.em_now) == (
        "answer", "North Office", 1.0, 1.0)


def test_exact_match_is_recomputed_and_a_wrong_published_value_shows(toy):
    _, _, frame = toy
    answer = by_key(frame)["pa", "TQ06"]
    assert (answer.shown, answer.em, answer.em_now) == ("7", 1.0, 0.0)


def test_the_answer_carries_its_question_judges_and_generation_code(toy):
    _, _, frame = toy
    answer = by_key(frame)["pa", "TQ04"]
    assert answer.type == "multi-hop" and answer.family == "2"
    assert answer.reference_sentences == 2
    assert answer.judges == (("judge-x", 1.0), ("judge-y", 1.0))
    assert (answer.gen_commit, answer.gen_code) == ("abc1234", "aaaa111111")
    assert by_key(frame)["wa", "TQ01"].judges == (("judge-x", 0.75),)


def test_appending_a_judge_attempt_changes_the_digest(toy):
    generation, judge, frame = toy
    path = judge / "vault-S__pa__r0__judge-x.jsonl"
    with path.open("a") as out:
        out.write(json.dumps({"corpus": "vault-S", "arm": "pa", "repeat": 0, "id": "TQ01",
                              "judge": "judge-x", "scores": {"answer_accuracy": 0.5},
                              "errors": {}}) + "\n")
    assert fr.frame_digest(generation, judge, "vault-S", 0) != frame.digest
    assert fr.judge_scores(judge, "vault-S", 0)["pa", "TQ01"]["judge-x"] == 0.5


def test_answer_keys_are_stable_and_name_no_arm():
    answer_key = fr.answer_key_of("vault-S", "pa", 0, "TQ01")
    assert answer_key.startswith("a") and len(answer_key) == 11
    assert answer_key == fr.answer_key_of("vault-S", "pa", 0, "TQ01")
    assert answer_key != fr.answer_key_of("vault-S", "pb", 0, "TQ01")


def test_an_empty_folder_gives_an_empty_frame(tmp_path):
    frame = fr.load_frame(tmp_path / "generation", tmp_path / "judge", QUESTIONS)
    assert (frame.answers, frame.error_rows, frame.unjudged) == ((), 0, 0)


def test_the_primary_judge_is_the_judge_of_the_ragas_table():
    from lrr.judge import JUDGE

    assert settings.PRIMARY_JUDGE == JUDGE
    from lrr.summary_judge import CORRECT_FROM

    assert settings.JUDGE_FROM == CORRECT_FROM == 0.75

"""Wording checks and leakage measures for the real-vault questions, all without a
model: term overlap against evidence and length-matched baselines, the longest run of
copied words, whether a question names a title, and the question file rules."""

import json

import pytest

from lrr.corpus import count_tokens
from lrr.next.real_vault import questions

NOTE = "Tasks are sorted by urgency score."
DOCS = {"E": NOTE, "N1": "Urgency is a score.", "N2": "Colours mark overdue items here.",
        "N3": "Dates are shown in the task list.",
        "N4": "Sorting tasks by due date and urgency score is the default order of the list."}
ASKED = "How does the urgency score sort tasks?"


def test_stop_words_are_scikit_learns_318():
    assert len(questions.ENGLISH_STOP_WORDS) == 318
    assert questions.content_terms(ASKED) == ["does", "urgency", "score", "sort", "tasks"]


@pytest.mark.parametrize(("question", "expected"), [
    (ASKED, 0.8), ("Which colour marks overdue items?", 0.0),
    ("What score do overdue tasks get?", 0.666667)])
def test_term_overlap_is_the_share_of_content_terms_a_note_matches(question, expected):
    assert round(questions.term_overlap(question, [NOTE]), 6) == expected


def test_excess_overlap_subtracts_length_matched_baselines():
    tokens = {note: count_tokens(text) for note, text in DOCS.items()}
    assert tokens == {"E": 7, "N1": 6, "N2": 6, "N3": 8, "N4": 16}
    assert questions.baseline_sets(["E"], tokens, 3) == [["N1"], ["N2"], ["N3"]]
    measured = questions.excess_overlap(ASKED, [["E"]], DOCS, tokens)
    assert [round(x, 6) for x in measured["baselines"]] == [0.4, 0.0, 0.2]
    assert round(measured["overlap"], 6) == 0.8
    assert round(measured["baseline"], 6) == 0.2
    assert round(measured["excess_overlap"], 6) == 0.6


def test_shared_run_counts_consecutive_words_copied_from_a_note():
    assert questions.shared_run("Tasks are sorted by urgency score now", NOTE, set()) == 6
    assert questions.shared_run(ASKED, NOTE, set()) == 2
    # A run that only repeats a note title is a name, not copied prose.
    assert questions.shared_run("Tasks are sorted by urgency score now", NOTE,
                                {"Tasks are sorted by urgency score"}) == 0
    assert questions.shared_run("Why are tasks sorted by urgency score?", NOTE,
                                {"Urgency Score"}) == 4


def test_only_a_whole_title_named_in_the_question_is_exempt():
    # By the design, a run equal to a note title does not count. Five words copied from
    # prose that are only part of a longer title still count as copied.
    note = "You can get tasks in current file with one query."
    title = {"How to get tasks in current file"}
    assert questions.shared_run("Can I get tasks in current file quickly?", note, title) == 5
    assert questions.shared_run("How to get tasks in current file?", note, title) == 0


def test_names_title_is_a_phrase_match_of_the_titles_terms():
    assert questions.names_title("How do I set dates?", "Dates") is True
    assert questions.names_title("Which date format?", "Editing Dates") is False
    assert questions.names_title("How is editing dates done?", "Editing Dates") is True


def test_duplicate_passages_find_notes_sharing_thirty_words():
    shared = " ".join(f"word{i}" for i in range(30))
    docs = {"A": f"start {shared} end", "B": f"other {shared}", "C": shared[:-7] + " x"}
    assert questions.duplicate_map(docs, 30) == {"A": ["B"], "B": ["A"], "C": []}


def test_question_file_rules(tmp_path):
    good = {field: None for field in questions.REQUIRED} | {
        "id": "T01", "evidence": [["A"], ["B"]], "spans": [[], []]}
    questions.check_question(good)
    with pytest.raises(ValueError, match="sits in more than one evidence group"):
        questions.check_question(good | {"evidence": [["A"], ["A", "B"]]})
    with pytest.raises(ValueError, match="lacks 'spans'"):
        questions.check_question({k: v for k, v in good.items() if k != "spans"})
    path = tmp_path / "q.jsonl"
    path.write_text('{"id": "Q1", "evidence": []}\n')
    assert questions.questions_sha(path) == (
        "b9eefee7136478e52376a1954afdb05ac3f639705a82d383612f904e5006ee2f")
    (tmp_path / "tasks_docs.jsonl").write_text(json.dumps(good) + "\n")
    assert [q["id"] for q in questions.load_real_questions("2", tmp_path)] == ["T01"]
    with pytest.raises(FileNotFoundError):
        questions.load_real_questions("1", tmp_path)

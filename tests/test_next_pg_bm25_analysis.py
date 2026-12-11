"""The client-side text forms of the pg_bm25 follow-up: FTS5's split and tokens, the
stop-word filter, and the subgroup of questions with a hyphenated number."""

import types

from lrr.corpus import load_questions
from lrr.next.pg_bm25 import analysis
from lrr.retrieval.index import query_terms


def test_presplit_turns_every_non_token_character_into_a_space():
    assert (analysis.presplit("INC-1083: payment-gateway (ADR-0160) 2023-07-18")
            == "INC 1083  payment gateway  ADR 0160  2023 07 18")


def test_presplit_splits_every_question_as_the_study_query_does():
    mismatches = [q["id"] for q in load_questions("vault-S")
                  if list(dict.fromkeys(analysis.presplit(q["question"]).lower().split()))
                  != query_terms(q["question"])]
    assert mismatches == []


def test_fts5_tokens_keep_order_and_duplicates_with_and_without_porter():
    text = ["The owners were running INC-1083"]
    assert analysis.fts5_tokens(text) == [["the", "owner", "were", "run", "inc", "1083"]]
    assert analysis.fts5_tokens(text, porter=False) == [
        ["the", "owners", "were", "running", "inc", "1083"]]
    assert analysis.fts5_tokens(["kiwi kiwi", "", "b a"]) == [["kiwi", "kiwi"], [], ["b", "a"]]


def test_drop_stop_removes_tokens_whose_raw_form_is_a_stop_word():
    stems = ["the", "owner", "were", "run", "inc", "1083"]
    raw = ["the", "owners", "were", "running", "inc", "1083"]
    assert analysis.drop_stop(stems, raw, frozenset({"the", "were"})) == [
        "owner", "run", "inc", "1083"]


def test_query_tokens_are_stemmed_one_by_one_with_duplicates_kept():
    assert analysis.fts5_query_tokens(["owner", "owners", "the"]) == ["owner", "owner", "the"]


def test_stop_set_keeps_the_words_the_server_reduces_to_nothing():
    sent = []

    class Conn:
        def execute(self, query, params=None):
            sent.append((query, params))
            return types.SimpleNamespace(fetchall=lambda: [("the",), ("were",)])

    assert analysis.stop_set(Conn(), ["were", "owner", "the", "the"]) == frozenset(
        {"the", "were"})
    assert sent[0][1] == (["owner", "the", "were"],)
    assert "ts_lexize('english_stem'" in sent[0][0]


def test_hyphen_number_marks_63_questions_and_58_answerable_ones():
    questions = load_questions("vault-S")
    marked = [q for q in questions if analysis.hyphen_number(q["question"])]
    assert len(marked) == 63
    assert sum(1 for q in marked if q["evidence"]) == 58
    assert analysis.hyphen_number("What caused INC-1083?")
    assert not analysis.hyphen_number("Who owns payment-gateway?")

"""How answer text is read before it is scored: numbers out of free text, and the
accent and dash folding of the public set's span normalisation."""

import pytest

from lrr.metrics import find_number, fold_text, score_answer, squad_normalise

SPAN_HIT = {"em": 1.0, "f1": 1.0, "abstained": 0.0}


@pytest.mark.parametrize(("text", "expected"), [
    ("INC-1029 lasted 131 minutes", 131.0),
    ("131", 131.0),
    ("131 minutes", 131.0),
    ("about 131", 131.0),
    ("-5", -5.0),
    ("it fell by -5", -5.0),
    ("1,234", 1234.0),
    ("1 234", 1234.0),
    ("1\u00a0234", 1234.0),
    ("1\u202f234", 1234.0),
    ("1\u2009234\u2009567", 1234567.0),
    ("3.5", 3.5),
    ("v2 shipped 7 fixes", 7.0),
])
def test_find_number_reads_the_answer_not_a_record_id(text, expected):
    assert find_number(text) == expected


def test_find_number_does_not_join_numbers_split_by_a_space():
    # "Q3" is a label, so the first candidate is the year. The answer broke the
    # digits-only rule and is still scored wrong, which is right.
    assert find_number("In Q3 2024 it closed 131 tickets") == 2024.0
    assert find_number("131 2024") == 131.0
    assert find_number("1 2345") == 1.0
    assert score_answer("In Q3 2024 it closed 131 tickets", ["131"], "number")["em"] == 0.0


def test_find_number_returns_none_without_a_candidate():
    assert find_number("INC-1029") is None
    assert find_number("no number here") is None


def test_number_answers_that_name_the_record_first_score_right():
    assert score_answer("INC-1029 lasted 131 minutes", ["131"], "number") == {
        "em": 1.0, "f1": 1.0, "abstained": 0.0}


# Every number question of data/questions/vault.jsonl, in the forms a well-formed
# answer takes. The new reading must score them all exactly as before (em 1.0);
# the full comparison against the old function was run once by a scratch script.
VAULT_NUMBER_GOLDS = ["563000", "650000", "2021", "2020", "385", "2010", "79000", "2009",
                      "2014", "3", "4", "2", "1", "2040000", "1415000", "3140000", "3270000",
                      "131", "349", "298", "317"]


@pytest.mark.parametrize("gold", VAULT_NUMBER_GOLDS)
@pytest.mark.parametrize("form", ["{}", "{} minutes", "about {}"])
def test_well_formed_vault_number_answers_still_score_right(gold, form):
    assert score_answer(form.format(gold), [gold], "number")["em"] == 1.0


def test_squad_normalise_folds_accents_and_unicode_dashes():
    assert squad_normalise("Michael Bublé") == "michael buble"
    assert squad_normalise("323\u2013272 BC") == "323272 bc"
    assert squad_normalise("a\u2010b\u2011c\u2012d\u2013e\u2014f\u2015g\u2212h") == "abcdefgh"


@pytest.mark.parametrize(("prediction", "gold"), [
    ("Michael Buble", "Michael Bublé"),
    ("323-272 BC", "323\u2013272 BC"),
    ("1950-1953", "1950\u20131953)"),
    ("Nicolás Maduro", "Nicolas Maduro"),
])
def test_aliases_match_without_accents_or_with_a_plain_hyphen(prediction, gold):
    assert score_answer(prediction, [gold], "aliases") == SPAN_HIT


def test_fold_text_maps_every_unicode_dash_to_a_plain_hyphen_and_drops_accents():
    # The dash must become "-", not vanish: "1950–1953" has to read as "1950-1953".
    dashes = "‐‑‒–—―−"
    assert fold_text(f"a{dashes}b") == "a-------b"
    assert fold_text("1950–1953") == "1950-1953"
    assert fold_text("Bublé naïve Ångström") == "Buble naive Angstrom"
    assert fold_text("plain-text, 42") == "plain-text, 42"

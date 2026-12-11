"""Metric values checked against hand-worked examples."""

import math

from lrr.metrics import (
    complete_at_k,
    find_date,
    mrr,
    ndcg_at_k,
    normalise,
    recall_at_k,
    score_answer,
    squad_normalise,
    token_f1,
)

EVIDENCE = [["a", "a2"], ["b"]]


def test_recall_counts_groups_not_documents():
    assert recall_at_k(["a", "a2", "x"], EVIDENCE, 3) == 0.5
    assert recall_at_k(["x", "b", "a2"], EVIDENCE, 3) == 1.0
    assert recall_at_k(["x", "b", "a2"], EVIDENCE, 2) == 0.5
    assert complete_at_k(["x", "b", "a2"], EVIDENCE, 3) == 1.0
    assert complete_at_k(["x", "b", "a2"], EVIDENCE, 2) == 0.0


def test_repeated_chunks_of_one_document_take_one_rank():
    assert recall_at_k(["x", "x", "x", "b"], EVIDENCE, 2) == 0.5
    assert mrr(["x", "x", "b"], EVIDENCE) == 0.5


def test_mrr_is_zero_without_a_hit():
    assert mrr(["x", "y"], EVIDENCE) == 0.0
    assert mrr(["a2"], EVIDENCE) == 1.0


def test_ndcg_credits_each_group_once():
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b"], EVIDENCE, 5) == 1.0
    assert math.isclose(ndcg_at_k(["a", "a2", "b"], EVIDENCE, 5), (1 + 0.5) / ideal)
    assert ndcg_at_k(["x", "y"], EVIDENCE, 5) == 0.0


def test_answer_scoring_by_kind():
    assert score_answer("The Zaetroth Office.", ["Zaetroth Office"], "entity")["em"] == 1.0
    assert score_answer("[[Ana Ruiz]]", ["Ana Ruiz"], "entity")["em"] == 1.0
    assert score_answer("12 March 2024", ["2024-03-12"], "date")["em"] == 1.0
    assert score_answer("March 12, 2024", ["2024-03-12"], "date")["em"] == 1.0
    assert score_answer("2024-03-13", ["2024-03-12"], "date")["em"] == 0.0
    assert score_answer("€980,000", ["980000"], "number")["em"] == 1.0
    assert score_answer("98.37%", ["98.37"], "number")["em"] == 1.0
    assert score_answer("47 minutes", ["48"], "number")["em"] == 0.0
    both = score_answer("INC-1140; INC-1110", ["INC-1110", "INC-1140"], "list")
    assert both == {"em": 1.0, "f1": 1.0, "abstained": 0.0}
    assert score_answer("INC-1110", ["INC-1110", "INC-1140"], "list")["f1"] == 2 / 3
    assert score_answer("NOT_FOUND", [], "none")["em"] == 1.0
    assert score_answer("Ana Ruiz", [], "none")["em"] == 0.0
    assert score_answer("NOT_FOUND", ["Ana Ruiz"], "entity") == {"em": 0.0, "f1": 0.0,
                                                                "abstained": 1.0}


def test_token_f1_partial_overlap():
    assert token_f1("an expired certificate", "an expired TLS certificate") == 0.8
    assert find_date("it renews on 3 July 2026") == "2026-07-03"


def test_aliases_accept_any_listed_form():
    gold = ["New York City", "NYC"]
    assert score_answer("NYC", gold, "aliases")["em"] == 1.0
    assert score_answer("New York", gold, "aliases") == {"em": 0.0, "f1": 0.8, "abstained": 0.0}
    assert score_answer("NYC", gold, "entity")["em"] == 0.0


def test_aliases_ignore_thousands_separators():
    assert score_answer("11,900", ["11900"], "aliases") == {"em": 1.0, "f1": 1.0,
                                                           "abstained": 0.0}
    assert score_answer("11900", ["11,900"], "aliases") == {"em": 1.0, "f1": 1.0,
                                                           "abstained": 0.0}


def test_aliases_ignore_articles_case_and_punctuation():
    assert score_answer("the Beatles", ["Beatles"], "aliases") == {"em": 1.0, "f1": 1.0,
                                                                  "abstained": 0.0}
    assert score_answer("an Qatar Stars League.", ["Qatar Stars League"],
                        "aliases")["em"] == 1.0


def test_aliases_take_the_best_f1_over_every_alias():
    gold = ["Nightwing / Dick Grayson", "Dick Grayson"]
    assert score_answer("Grayson", gold, "aliases") == {"em": 0.0, "f1": 2 / 3,
                                                        "abstained": 0.0}


def test_aliases_do_not_convert_date_formats():
    # Only the prompt keeps an ISO date out of a MuSiQue answer; scoring does not convert.
    assert score_answer("1942-02-15", ["15 February 1942"], "aliases") == {
        "em": 0.0, "f1": 0.0, "abstained": 0.0}


def test_squad_normalisation_removes_punctuation_instead_of_splitting_on_it():
    assert squad_normalise("The U.S. Army's 1,200 men!") == "us armys 1200 men"
    assert normalise("The U.S. Army's 1,200 men!") == "u s army s 1 200 men"

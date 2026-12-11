"""The classifier router: standardisation, the regularised logistic fit, the choice of
lambda by leave-one-seed-out cross-validation, and the training questions drawn from
other seeds with every test text removed."""

import numpy as np
import pytest

from lrr.next.router import classifier
from lrr.vault.chains import Question


def test_standardise_uses_the_training_mean_and_spread_and_copies():
    train, other = np.array([[0.0], [2.0]]), np.array([[3.0]])
    scaled_train, scaled_other = classifier.standardise(train, other)
    assert scaled_train[:, 0].tolist() == pytest.approx([-1.0, 1.0], rel=1e-5)
    assert scaled_other[:, 0].tolist() == pytest.approx([2.0], rel=1e-5)
    assert train.tolist() == [[0.0], [2.0]]
    assert other.tolist() == [[3.0]]


def test_fit_separates_symmetric_data_with_no_bias():
    x = np.array([[2.0, 0.0], [1.5, 0.2], [-2.0, 0.0], [-1.5, -0.2]])
    y = np.array([1, 1, 0, 0])
    w = classifier.fit(x, y, 1.0)
    assert w.shape == (3,)
    assert classifier.route(x, w, 0.5).tolist() == [True, True, False, False]
    assert classifier.proba(np.array([[0.0, 0.0]]), w)[0] == pytest.approx(0.5, abs=1e-6)


def test_a_larger_lambda_shrinks_the_weights():
    x = np.array([[2.0, 0.0], [1.5, 0.2], [-2.0, 0.0], [-1.5, -0.2]])
    y = np.array([1, 1, 0, 0])
    small, large = classifier.fit(x, y, 0.01), classifier.fit(x, y, 100.0)
    assert abs(large[0]) < abs(small[0])


def test_f1_counts_hits_against_misses():
    y = np.array([1, 1, 0, 0])
    assert classifier.f1(y, np.array([True, False, True, False])) == 0.5
    assert classifier.f1(y, np.array([False, False, False, False])) == 0.0


def test_ties_in_mean_f1_go_to_the_larger_lambda():
    scores = {0.01: 0.5, 0.1: 0.8, 1.0: 0.8, 10.0: 0.5, 100.0: 0.5}
    assert classifier.choose_lambda(scores) == 1.0
    assert classifier.choose_lambda({0.1: 0.8000001, 1.0: 0.8}) == 1.0
    assert classifier.choose_lambda({0.1: 0.81, 1.0: 0.8}) == 0.1


def test_cross_validation_scales_on_the_training_folds_only(monkeypatch):
    seen = []
    real = classifier.standardise

    def spy(train, *others):
        seen.append(train.shape)
        return real(train, *others)

    monkeypatch.setattr(classifier, "standardise", spy)
    x = np.array([[2.0, 0.0], [-2.0, 0.0], [1.5, 0.0], [-1.5, 0.0]])
    y = np.array([1, 0, 1, 0])
    seeds = np.array([1, 1, 2, 2])
    assert classifier.cv_scores(x, y, seeds, (1.0,)) == {1.0: [1.0, 1.0]}
    assert seen == [(2, 2), (2, 2)]


def _question(text: str, label: bool = False) -> Question:
    return Question("F001", "factoid", "lead", text, ["x"], "entity", "r", [["n"]], 0, label)


def test_training_drops_test_texts_then_duplicates_keeping_the_lowest_seed(monkeypatch):
    made = {1: [_question("a?"), _question("b?", True)], 2: [_question("b?"), _question("c?")]}
    monkeypatch.setattr(classifier, "build_questions", lambda seed: made[seed])
    kept, counts = classifier.training_questions((1, 2), {"a?"})
    assert [q["question"] for q in kept] == ["b?", "c?"]
    assert [q["seed"] for q in kept] == [1, 2]
    assert kept[0]["sql_friendly"] is True
    assert counts == {"dropped_test": 1, "dropped_dup": 1, "kept": 2}


def test_ghost_template_false_examples_are_counted(monkeypatch):
    kept = [{"question": "Who leads Project Vliotro?", "sql_friendly": False},
            {"question": "Who leads Project Alpha?", "sql_friendly": True},
            {"question": "Who mentors Ana?", "sql_friendly": False}]
    assert classifier.ghost_false_kept(kept) == 1


def test_train_picks_lambda_by_cross_validation_and_routes_new_vectors(monkeypatch):
    texts = {"count one?": [1.0, 0.0], "count two?": [0.9, 0.1], "who one?": [-1.0, 0.0],
             "who two?": [-0.9, -0.1], "count three?": [1.1, 0.0], "who three?": [-1.1, 0.0]}
    made = {1: [_question("count one?", True), _question("who one?")],
            2: [_question("count two?", True), _question("who two?")],
            3: [_question("count three?", True), _question("who three?")]}
    monkeypatch.setattr(classifier, "build_questions", lambda seed: made[seed])

    def vectors(items):
        return np.array([texts[t] for t in items])

    model = classifier.train((1, 2, 3), set(), vectors, grid=(1.0, 10.0))
    assert model["lambda"] == 10.0
    assert model["counts"] == {"dropped_test": 0, "dropped_dup": 0, "kept": 6}
    assert [c["lambda"] for c in model["cv"]] == [1.0, 10.0]
    assert model["cv"][0]["f1_per_fold"] == [1.0, 1.0, 1.0]
    test = np.array([[0.8, 0.0], [-0.8, 0.0]])
    assert classifier.decide(model, test, 0.5).tolist() == [True, False]

"""The global question set: truths computed from the world model at both vault sizes,
the threshold and tie rules, the evidence groups, and the vault check."""

from collections import Counter

import pytest

from lrr.corpus import ROOT, check_evidence
from lrr.next.global_q import facts, questions, settings
from lrr.vault.world import build_world

HAVE_S = (ROOT / "data" / "vault" / "S" / "MANIFEST.json").exists()
HAVE_L = (ROOT / "data" / "vault" / "L" / "MANIFEST.json").exists()
needs_s = pytest.mark.skipif(not HAVE_S, reason="data/vault/S is not generated")
needs_l = pytest.mark.skipif(not HAVE_L, reason="data/vault/L is not generated")

CAUSES_S = ["a batch job that overlapped with peak traffic",
            "a certificate pinned to the wrong region", "a partial network partition",
            "a retry storm after a dependency timeout", "a secret rotated in only one region",
            "an unbounded queue consumer", "an unindexed query introduced in a release"]
CAUSES_L = ["a batch job that overlapped with peak traffic", "a partial network partition",
            "a retry storm after a dependency timeout", "a time-zone bug in a scheduling rule",
            "an unbounded queue consumer"]
TOP_DETECTION_S = ["a canary comparison job", "a partner's status email",
                   "a synthetic checkout probe", "an on-call engineer's manual check"]


@pytest.fixture(scope="module")
def small():
    return {q["id"]: q for q in questions.build_global("S")}


@pytest.fixture(scope="module")
def large():
    return {q["id"]: q for q in questions.build_global("L")}


def test_threshold_rule_and_ties():
    assert facts.threshold(Counter({"a": 4, "b": 3, "c": 3, "d": 1}), cap=3) == (3, ["a", "b", "c"])
    assert facts.threshold(Counter({"a": 4, "b": 3, "c": 3, "d": 1}), cap=2) == (4, ["a"])
    assert facts.threshold(Counter({"a": 2, "b": 2, "c": 2, "d": 1}), cap=2) == (
        2, ["a", "b", "c"])
    assert facts.top_tied(Counter({"a": 3, "b": 3, "c": 1})) == ["a", "b"]


def test_vocabulary_caps_and_the_list_everything_baseline():
    assert facts.vocab_cap(tuple("abcdefghij")) == 3
    assert facts.vocab_cap(tuple(str(i) for i in range(28))) == 7
    assert round(facts.all_vocab_f1(7, 28), 6) == 0.4
    assert round(facts.all_vocab_f1(2, 10), 6) == 0.333333
    assert round(facts.all_vocab_f1(4, 8), 6) == 0.666667
    assert round(facts.all_vocab_f1(1, 8), 6) == 0.222222


def test_a_division_can_tie_four_detection_methods_at_the_top():
    top = facts.division_facts(build_world(20261209, 5)[0])["top_detection"]
    assert len(top["answer"]) == 4
    assert len(top["evidence"]) == 8


def test_the_division_picks_are_fixed():
    assert questions.division_picks() == [4, 0, 1, 0, 2, 3]


def test_the_set_has_every_question_of_the_run_order(small):
    assert set(small) == set(settings.RUN_ORDER)
    assert len(small) == 24
    corpus = [q for q in small.values() if q["scope"] == "corpus"]
    assert len(corpus) == 18
    assert len({q["family"] for q in corpus}) == 12


def test_small_vault_truths(small):
    numbers = {"GC01": "45", "GC02": "8", "GC03": "7", "GC04": "12", "GC05": "9",
               "GC06": "10467", "GC14": "2"}
    for qid, value in numbers.items():
        assert small[qid]["answer"] == [value], qid
    assert small["GC10"]["answer"] == ["a CRUD data model"]
    assert small["GC11"]["answer"] == ["the benchmark showed it held under peak load"]
    assert small["GC07"]["threshold"] == 3
    assert small["GC07"]["answer"] == CAUSES_S
    assert small["GC08"]["answer"] == TOP_DETECTION_S
    assert small["GC13"]["threshold"] == 3
    assert small["GC13"]["answer"] == ["error tracking", "feature flags"]
    assert small["GT01"]["answer"] == CAUSES_S
    assert small["GT02"]["answer"] == TOP_DETECTION_S
    assert small["GT04"]["answer"] == ["a CRUD data model"]
    assert small["GT03"]["answer"] == ["it kept the migration reversible",
                                       "it made the failure mode visible instead of silent",
                                       "the benchmark showed it held under peak load"]
    assert small["GC12"]["counts"]["Rust"] == 8
    assert small["GC12"]["counts"]["TypeScript"] == 2
    assert sorted(small["GC09"]["counts"].values(), reverse=True) == [7, 7, 7, 7, 6, 4, 4, 3]


def test_large_vault_truths(large):
    numbers = {"GC01": "360", "GC02": "85", "GC03": "81", "GC04": "105", "GC05": "73",
               "GC06": "74221", "GC14": "6"}
    for qid, value in numbers.items():
        assert large[qid]["answer"] == [value], qid
    assert large["GC08"]["answer"] == ["an error-budget dashboard"]
    assert large["GC11"]["answer"] == ["it made the failure mode visible instead of silent"]
    assert large["GC07"]["threshold"] == 16
    assert large["GC07"]["answer"] == CAUSES_L
    assert large["GC13"]["threshold"] == 18
    assert large["GC13"]["answer"] == ["CDN", "log analytics", "payment processing"]
    assert large["GT02"]["answer"] == ["a queue-depth alarm", "an error-budget dashboard"]
    assert large["GT04"]["answer"] == ["Kafka", "a CRUD data model", "a static export",
                                       "nightly batch loads"]


def test_division_questions_keep_their_truth_across_sizes(small, large):
    expected = {"GD01": ["3"], "GD02": ["INC-1038"],
                "GD03": ["a customer support escalation", "a latency SLO burn alert"],
                "GD04": ["1304000"], "GD05": ["1641"], "GD06": ["Project Dogult"]}
    for qid, answer in expected.items():
        assert small[qid]["answer"] == answer, qid
        assert large[qid]["answer"] == answer, qid
        assert small[qid]["question"] == large[qid]["question"]
    assert "Hiagaem Division" in small["GD01"]["question"]


def test_list_everything_baselines_are_stored(small, large):
    assert round(small["GC07"]["all_vocab_f1"], 6) == 0.4
    assert round(small["GC13"]["all_vocab_f1"], 6) == 0.333333
    assert round(small["GT02"]["all_vocab_f1"], 6) == 0.666667
    assert round(large["GC08"]["all_vocab_f1"], 6) == 0.222222
    assert round(large["GC07"]["all_vocab_f1"], 6) == 0.30303
    assert small["GC01"]["all_vocab_f1"] is None


@needs_s
def test_evidence_groups_are_disjoint_and_name_real_notes(small):
    titles = {path.stem for path in (ROOT / "data" / "vault" / "S").rglob("*.md")}
    for q in small.values():
        check_evidence(q)
        assert q["evidence"], q["id"]
        assert {d for group in q["evidence"] for d in group} <= titles, q["id"]
        assert set(q["scope_notes"]) <= titles, q["id"]
    assert len(small["GC01"]["evidence"]) == 45
    assert all(len(group) == 2 for group in small["GC03"]["evidence"])
    assert len(small["GC05"]["evidence"]) == 9
    assert all(len(group) == 1 for group in small["GC05"]["evidence"])
    assert len(small["GC05"]["alt_evidence"]) == 4
    assert len(small["GC02"]["scope_notes"]) == 45
    assert [q["id"] for q in small.values() if q["structural"]] == ["GC01"]


def test_evidence_sizes_match_the_measured_groups(small, large):
    sizes = {"GC01": (45, 360), "GC02": (8, 85), "GC03": (7, 81), "GC04": (12, 105),
             "GC05": (9, 73), "GC06": (45, 360), "GC07": (22, 85), "GC08": (28, 55),
             "GC09": (45, 360), "GC10": (3, 15), "GC11": (8, 40), "GC12": (40, 320),
             "GC13": (7, 57), "GC14": (5, 21), "GT01": (22, 85), "GT02": (28, 107),
             "GT03": (21, 112), "GT04": (3, 54)}
    for qid, (s, l) in sizes.items():
        assert (len(small[qid]["evidence"]), len(large[qid]["evidence"])) == (s, l), qid


@needs_s
def test_the_vault_on_disk_must_be_the_one_the_truth_describes(monkeypatch):
    questions.require_vault("S")
    monkeypatch.setattr(questions, "manifest_sha", lambda size: "0" * 64)
    with pytest.raises(ValueError, match="MANIFEST"):
        questions.require_vault("S")


@needs_l
def test_the_large_vault_on_disk_matches_too():
    questions.require_vault("L")


def test_the_question_hash_is_fixed_and_follows_the_truth():
    # The digests the trial printed for the question sets of both sizes.
    small = questions.build_global("S")
    assert questions.questions_sha(small)[:12] == "e0aeb0dfa258"
    assert questions.questions_sha(questions.build_global("L"))[:12] == "50659689db25"
    changed = [q | {"answer": ["46"]} if q["id"] == "GC01" else q for q in small]
    assert questions.questions_sha(changed)[:12] != "e0aeb0dfa258"
    stamped = [q | {"code": "x", "commit": "y"} for q in small]
    assert questions.questions_sha(stamped)[:12] == "e0aeb0dfa258"  # provenance is left out


def test_every_row_carries_what_the_runner_and_error_rows_need(small):
    for q in small.values():
        assert q["type"] == "global"
        assert q["subtype"] == q["family"]
        assert q["answer_kind"] == q["kind"]
        assert q["reference"]
    assert small["GC09"]["vocab"] == "monitors"
    assert small["GD02"]["vocab"] is None

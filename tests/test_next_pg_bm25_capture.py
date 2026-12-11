"""Scoring one ranking of chunks and collecting the rankings of every build."""

import numpy as np
import pytest
from next_pg_bm25_toy import toy_inputs, toy_query

from lrr.next.pg_bm25 import capture
from lrr.next.pg_bm25.inputs import make_query
from lrr.next.pg_bm25.settings import Ranking


def test_notes_are_ranked_over_the_chunks_and_scored_as_the_published_rows():
    row = capture.score_ranking([3, 0, 3, 1], ["A", "B", "C", "D"], [["B"]])
    assert row["notes"] == ["D", "A", "B"]
    assert row["recall@5"] == 1.0
    assert row["recall@10"] == 1.0
    assert row["complete@5"] == 1.0
    assert row["mrr"] == pytest.approx(1 / 3)


def test_an_unanswerable_question_has_no_scores():
    row = capture.score_ranking([0, 1], ["A", "B"], [])
    assert row["notes"] == ["A", "B"]
    assert [row[m] for m in ("recall@5", "recall@10", "complete@5", "mrr")] == [None] * 4


class FakeStore:
    name = "fake"
    variants = ("v",)

    def __init__(self):
        self.calls = []

    def fresh(self):
        self.calls.append("fresh")

    def drop(self):
        self.calls.append("drop")

    def build(self, _inputs):
        self.calls.append("build")
        return {}

    def settle(self):
        self.calls.append("settle")
        return {}

    def use_variant(self, variant, probe, k):
        self.calls.append(f"use {variant}")

    def rank(self, query, k, variant):
        return Ranking(((1, 2.0),))


def test_every_build_is_ranked_and_kept_by_build_and_variant():
    store = FakeStore()
    kept = capture.collect_builds(store, object(), ["q1"], builds=2, k=30)
    assert {b: {v: [r.hits for r in rs] for v, rs in by.items()} for b, by in kept.items()} == {
        0: {"v": [((1, 2.0),)]}, 1: {"v": [((1, 2.0),)]}}
    assert store.calls == ["fresh", "drop", "build", "settle", "use v"] * 2


def test_builds_that_ranked_differently_fail_the_same_across_builds_check():
    same = {0: {"v": [Ranking(((1, 2.0),)), Ranking(((2, 1.0),))]},
            1: {"v": [Ranking(((1, 2.0),)), Ranking(((2, 1.0),))]}}
    moved = {0: {"v": [Ranking(((1, 2.0),)), Ranking(((2, 1.0),))]},
             1: {"v": [Ranking(((1, 2.0),)), Ranking(((3, 1.0),))]}}
    ids = ["Q1", "Q2"]
    assert capture.same_across_builds("s", moved, ids)[0] == {
        "check": "same_across_builds", "store": "s", "variant": "v", "passed": False,
        "failed_ids": ["Q2"], "detail": "2 builds"}
    assert capture.same_across_builds("s", same, ids)[0]["passed"] is True


class TopkStore:
    """Index and full scans that agree except on Q03, whose full pass finds a higher
    score."""

    name = "pg_textsearch"

    def __init__(self):
        self.full_calls = 0

    def rank(self, query, k, variant):
        return Ranking(((1, -2.0), (2, -1.0)))

    def full_scan(self, query, k, variant):
        self.full_calls += 1
        return Ranking(((1, -2.5 if query.id == "Q03" else -2.0000001), (2, -1.0)))


def test_the_topk_check_scores_a_fixed_sample_of_the_first_questions():
    store = TopkStore()
    queries = [toy_query("kiwi", f"Q{i:02}") for i in range(25)]
    found = capture.topk_check(store, queries, "question", 30)
    assert store.full_calls == 20
    assert found == {"check": "topk_exact", "store": "pg_textsearch", "variant": "question",
                     "passed": False, "failed_ids": ["Q03"],
                     "detail": "first 20 of 25 questions, top 30, relative tolerance 1e-05"}


def test_vector_recall_is_the_share_of_the_exact_top_pool_by_value():
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.5, 0.5]], dtype=np.float32)
    query = make_query("Q1", "kiwi", np.array([1, 0], dtype=np.float32), frozenset())
    assert capture.vector_recall([0, 1], vectors, query, pool=2) == 1.0
    assert capture.vector_recall([0, 3], vectors, query, pool=2) == 0.5
    # every chunk is in the top 30 of four, so two found is half
    assert capture.vector_recall([1, 0], vectors, query) == 0.5


def test_the_vector_check_covers_the_exact_variants_only():
    rows = [{"id": "Q1", "variant": "question", "vector_recall@30": 1.0},
            {"id": "Q2", "variant": "question", "vector_recall@30": 0.5},
            {"id": "Q1", "variant": "question-ef40", "vector_recall@30": 0.2}]
    assert capture.vector_check("pg_textsearch-hybrid", rows) == [
        {"check": "vector_exact", "store": "pg_textsearch-hybrid", "variant": "question",
         "passed": False, "failed_ids": ["Q2"],
         "detail": "exact top 30 by score value within 1e-05"}]


def test_the_code_check_compares_the_code_at_the_end_with_the_start():
    base = {"code": "aaaa111111", "commit": "abc1234", "size": "S"}
    assert capture.code_check(base, {"code": "aaaa111111", "commit": "abc1234"}) == {
        "check": "code_constant", "store": "", "variant": "", "passed": True,
        "failed_ids": [], "detail": "start aaaa111111, end aaaa111111"}
    moved = capture.code_check(base, {"code": "bbbb222222", "commit": "abc1234"})
    assert (moved["passed"], moved["detail"]) == (False, "start aaaa111111, end bbbb222222")


class HybridStore:
    name = "pg_textsearch-hybrid"
    variants = ("question",)

    def parts(self, query, variant):
        return [1, 0], [1, 0, 2, 3], 2


def test_a_hybrid_row_counts_the_zero_rows_its_lexical_part_dropped():
    kept = {0: {"question": [Ranking(((1, 0.03), (0, 0.02), (2, 0.01)))]}}
    asked = [{"id": "Q1", "type": "factoid", "subtype": "office", "question": "kiwi?",
              "evidence": [["Beta"]]}]
    [row] = capture.ranking_rows(HybridStore(), kept, toy_inputs(), [toy_query("kiwi")],
                                 asked, {"code": "c"}, "hybrid")
    assert (row["chunks"], row["notes"], row["zero_dropped"]) == ([1, 0, 2],
                                                                   ["Beta", "Alpha", "Gamma"], 2)
    assert (row["lexical_chunks"], row["vector_recall@30"], row["mrr"]) == ([1, 0], 1.0, 1.0)

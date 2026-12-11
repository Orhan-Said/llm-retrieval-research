"""The recall probe for approximate indexes, with a fake store over a toy corpus.

The toy corpus is 24 unit vectors on a circle, 5 degrees apart, so every exact
answer can be read off by hand: row i sits at 5*i degrees, and the nearest rows to
any point are the ones with the closest angle.
"""

import numpy as np
import pytest

from lrr.bench import probe_ann
from lrr.bench.data import BenchData, exact_kth
from lrr.bench.steps import StoreSteps


@pytest.fixture(autouse=True)
def fixed_versions(monkeypatch):
    """No git and no question file in these tests: made-up stamps stand in. Set even
    where the module lacks the name, so on code without the stamps a test fails on its
    own assertion instead of every test erroring here."""
    monkeypatch.setattr(probe_ann, "versions", lambda: {"commit": "abc1234", "code": "c0de"},
                        raising=False)
    monkeypatch.setattr(probe_ann, "questions_sha", lambda corpus: f"sha of {corpus}",
                        raising=False)


def unit(degrees: list[float]) -> np.ndarray:
    angles = np.radians(np.asarray(degrees, dtype=np.float64))
    return np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)


def circle() -> BenchData:
    vectors = unit([5.0 * i for i in range(24)])
    questions = unit([1.0, 106.0])
    return BenchData("T", [f"chunk {i}" for i in range(24)], [f"n{i}" for i in range(24)],
                     vectors, ["near row 0", "near row 21"], questions,
                     exact_kth(vectors, questions))


class FakeIndex(StoreSteps):
    """Ranks the built rows exactly, then spoils the answer as the variant says:
    'lossy' swaps the tenth row for the farthest one, 'self-and-far' keeps only
    the nearest row and fills the rest with the nine farthest."""

    def __init__(self) -> None:
        self.name = "fake"
        self.variants = ("exact", "lossy", "self-and-far")
        self.events: list[str] = []
        self.built: list[np.ndarray] = []
        self.vectors = np.zeros((0, 2), np.float32)
        self.segments = 0

    def fresh(self) -> None:
        self.events.append("fresh")

    def drop(self) -> None:
        self.events.append("drop")

    def build(self, data: BenchData) -> dict[str, float]:
        self.events.append("build")
        self.vectors = data.vectors
        self.built.append(data.vectors)
        self.segments = 3
        return {}

    def use_variant(self, variant, probe, k) -> None:
        self.events.append(f"use:{variant}")

    def search(self, vector: np.ndarray, k: int, variant: str) -> list[int]:
        self.segments = 2  # the store merges segments while it is being queried
        ranked = [int(i) for i in np.argsort(-(self.vectors @ vector), kind="stable")]
        if variant == "lossy":
            return ranked[:k - 1] + [ranked[-1]]
        if variant == "self-and-far":
            return ranked[:1] + ranked[-(k - 1):]
        return ranked[:k]

    def info(self) -> dict:
        return {"segments": self.segments}


def test_sampled_ids_are_sorted_seeded_and_avoid_the_excluded_rows():
    first = probe_ann.sample_ids(20, 5, seed=7, exclude=range(10))
    assert len(first) == 5
    assert first == sorted(first)
    assert all(10 <= i < 20 for i in first)
    assert probe_ann.sample_ids(20, 5, seed=7, exclude=range(10)) == first
    assert len({tuple(probe_ann.sample_ids(20, 5, seed=s)) for s in range(10)}) > 1


def test_the_id_hash_is_the_sha256_of_the_sorted_ids():
    # printf '1,2,3' | shasum -a 256
    assert probe_ann.ids_hash([3, 1, 2]) == "8a6ae15122001229"


def test_held_out_rows_are_left_out_of_the_build_and_of_the_exact_answers():
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    assert parts.indexed_ids == list(range(22))
    assert parts.indexed.vectors.shape == (22, 2)
    assert parts.indexed.docs == [f"n{i}" for i in range(22)]
    # Row 22 (110 degrees) is a held-out query: its exact top ten over the indexed
    # rows are rows 21 down to 12 (105 to 60 degrees), so the tenth best is row 12.
    assert parts.held_out.query_vectors.shape == (2, 2)
    assert parts.held_out.kth[0] == pytest.approx(np.cos(np.radians(50.0)), abs=1e-6)
    # The question at 106 degrees would have row 22 (4 degrees away) in its top ten
    # if that row were indexed; without it the tenth best is row 12, 46 degrees away.
    assert parts.indexed.kth[1] == pytest.approx(np.cos(np.radians(46.0)), abs=1e-6)
    # In-index queries keep the position of their own row in the indexed set.
    assert parts.own == [0, 21]


def test_a_sampled_split_keeps_the_two_chunk_samples_apart():
    parts = probe_ann.make_split(circle(), count=4, seed=11)
    assert len(parts.held_out_ids) == 4 and len(parts.in_index_ids) == 4
    assert not set(parts.held_out_ids) & set(parts.in_index_ids)
    assert sorted(parts.indexed_ids + parts.held_out_ids) == list(range(24))
    assert set(parts.in_index_ids) <= set(parts.indexed_ids)


def test_an_in_index_query_does_not_score_its_own_row():
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    data = parts.in_index
    # Row 0 returned with nine far rows: the old scoring gave 0.1 for the self match.
    assert probe_ann.recall_without_own(data, 0, [0, 13, 14, 15, 16, 17, 18, 19, 20, 21],
                                        own=0) == 0.0
    # Itself and eight of its nine true neighbours: 8 of 9, where the old gave 0.9.
    assert probe_ann.recall_without_own(data, 0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 21],
                                        own=0) == pytest.approx(8 / 9)
    # All nine others found without the query's own row: full recall.
    assert probe_ann.recall_without_own(data, 0, list(range(1, 11)), own=0) == 1.0


def test_every_build_is_scored_for_all_three_kinds_of_query():
    store = FakeIndex()
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    rows = probe_ann.probe_store(store, parts, builds=2, evidence=[[["n9"]], []])
    assert len(rows) == 2 * 3 * 3
    recall = {(r["build"], r["variant"], r["queries"]): r["recall@10"] for r in rows}
    for build in (0, 1):
        assert recall[(build, "exact", "questions")] == 1.0
        assert recall[(build, "exact", "held-out chunks")] == 1.0
        assert recall[(build, "exact", "in-index chunks")] == 1.0
        assert recall[(build, "lossy", "questions")] == 0.9
        assert recall[(build, "lossy", "held-out chunks")] == 0.9
        assert recall[(build, "lossy", "in-index chunks")] == 0.8889
        assert recall[(build, "self-and-far", "questions")] == 0.1
        assert recall[(build, "self-and-far", "held-out chunks")] == 0.1
        assert recall[(build, "self-and-far", "in-index chunks")] == 0.0
    # the build never saw the held-out rows
    assert all(len(v) == 22 for v in store.built)
    assert not any(np.allclose(v, unit([110.0])[0]) for v in store.built[0])


def test_a_probe_row_records_what_it_needs_to_be_traced():
    store = FakeIndex()
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    rows = probe_ann.probe_store(store, parts, builds=1, evidence=[[["n9"]], []])
    row = next(r for r in rows if r["variant"] == "lossy" and r["queries"] == "in-index chunks")
    assert {k: row[k] for k in ("size", "store", "build", "n", "queries_with_full_recall",
                                "errors", "seed", "held_out", "held_out_hash",
                                "in_index_hash", "indexed_rows", "segments",
                                "segments_after")} == {
        "size": "T", "store": "fake", "build": 0, "n": 2, "queries_with_full_recall": 0,
        "errors": 0, "seed": 5, "held_out": 2,
        "held_out_hash": "5a803d4c93b72850",  # printf '22,23' | shasum -a 256
        "in_index_hash": "4b7e79a6c197a6b5",  # printf '0,21' | shasum -a 256
        "indexed_rows": 22, "segments": 3, "segments_after": 2}
    assert "evidence_recall@10" not in row
    # Evidence: question 0 needs note n9, its tenth nearest row; question 1 has none.
    by = {(r["variant"], r["queries"]): r for r in rows}
    assert (by[("exact", "questions")]["evidence_recall@10"],
            by[("exact", "questions")]["evidence_recall@10_exact"]) == (1.0, 1.0)
    assert (by[("lossy", "questions")]["evidence_recall@10"],
            by[("lossy", "questions")]["evidence_recall@10_exact"]) == (0.0, 1.0)
    assert store.events == ["fresh", "drop", "build", *[
        f"use:{v}" for v in store.variants for _ in range(3)], "drop"]


class Flaky(FakeIndex):
    def search(self, vector, k, variant):
        if variant == "lossy" and vector[1] > 0.9:  # the queries near 90 degrees and up
            raise TimeoutError("slow")
        return super().search(vector, k, variant)


def test_a_query_that_raises_scores_zero_and_is_counted():
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    rows = probe_ann.probe_store(Flaky(), parts, builds=1, evidence=[[["n9"]], []])
    by = {(r["variant"], r["queries"]): r for r in rows}
    # question 1 (106 degrees) raises: 0.9 and 0.0 average to 0.45
    assert (by[("lossy", "questions")]["recall@10"], by[("lossy", "questions")]["errors"]) == (
        0.45, 1)
    # both held-out rows (110 and 115 degrees) raise
    assert (by[("lossy", "held-out chunks")]["recall@10"],
            by[("lossy", "held-out chunks")]["errors"]) == (0.0, 2)
    assert by[("exact", "questions")]["errors"] == 0


def test_every_probe_row_names_the_code_the_questions_and_the_row_format():
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    rows = probe_ann.probe_store(FakeIndex(), parts, builds=2, evidence=[[["n9"]], []])
    assert len(rows) == 18
    assert {(r["commit"], r["code"], r["format"], r["questions_sha"]) for r in rows} == {
        ("abc1234", "c0de", 2, "sha of vault-S")}


def test_every_probe_row_carries_what_the_summary_reads_without_a_default():
    parts = probe_ann.split(circle(), held_out=[22, 23], in_index=[0, 21], seed=5)
    rows = probe_ann.probe_store(FakeIndex(), parts, builds=2, evidence=[[["n9"]], []])
    assert {(r["seed"], r["held_out_hash"], r["segments"], r["segments_after"])
            for r in rows} == {(5, "5a803d4c93b72850", 3, 2)}
    assert sorted({r["errors"] for r in rows}) == [0]


def test_the_probe_scores_evidence_on_the_question_file_its_rows_name(monkeypatch):
    asked: list[str] = []

    def questions(corpus):
        asked.append(corpus)
        return [{"evidence": [["n9"]]}, {"evidence": []}]

    monkeypatch.setattr(probe_ann, "load", lambda size: circle())
    monkeypatch.setattr(probe_ann, "load_questions", questions)
    monkeypatch.setattr(probe_ann, "stores", lambda: iter([FakeIndex()]))
    rows = probe_ann.probe("XL", builds=1)
    assert asked == ["vault-S"]
    assert {r["questions_sha"] for r in rows} == {"sha of vault-S"}

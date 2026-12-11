import json
import time

import pytest

from lrr.bench import harness

VERSIONS = {"commit": "abc1234", "code": "c0de"}


@pytest.fixture(autouse=True)
def fixed_versions(monkeypatch):
    """No git in these tests: every run is stamped with the same made-up version. Set
    even where the module lacks the name, so on code without the stamp a test fails on
    its own assertion instead of every test erroring here."""
    monkeypatch.setattr(harness, "versions", lambda: dict(VERSIONS), raising=False)


class FakeStore:
    name = "fake"
    variants = ("fast", "slow")

    def __init__(self, fresh_s: float = 0.0):
        self.dropped = self.built = 0
        self.fresh_s = fresh_s
        self.events: list[str] = []
        self.sizes = self.infos = 0

    def fresh(self):
        self.events.append("fresh")
        time.sleep(self.fresh_s)

    def drop(self):
        self.events.append("drop")
        self.dropped += 1

    def build(self, _data):
        self.events.append("build")
        self.built += 1
        return {"load_s": 0.25, "settle_s": 1000.0}

    def use_variant(self, variant, probe, k):
        self.events.append(f"use {variant} {probe} {k}")

    def search(self, query, k, variant):
        if query == "boom":
            raise TimeoutError("no answer")
        if query == "short":
            return [1]
        return list(range(k)) if variant == "slow" else list(range(1, k + 1))

    def floor(self):
        return None

    def settle(self):
        self.events.append("settle")
        return {"settle_wait_s": 3.0}

    def size_bytes(self):
        self.events.append("size")
        self.sizes += 1
        return {"allocated": 1000 * self.sizes, "apparent": 100}

    def info(self):
        self.events.append("info")
        self.infos += 1
        return {"index": "pretend", "segments": self.infos}


def overlap(_variant, _i, rows):
    return len(set(rows) & {0, 1, 2}) / 3


def test_rotate_moves_the_start_and_wraps():
    assert harness.rotate(["a", "b", "c"], 1) == ["b", "c", "a"]
    assert harness.rotate(["a", "b", "c"], 5) == ["c", "a", "b"]


def test_a_query_that_raises_scores_zero_and_has_no_latency():
    # Changed with finding #96: the query that raised used to be left out of quality,
    # which let a failing store look better. It now counts as an answer that found nothing.
    result = harness.query_pass(FakeStore(), "fast", ["q1", "boom", "short", "q2"], 3, overlap,
                                expect=3, task=lambda _v, i, _rows: None if i == 0 else 1.0)
    assert result["errors"] == 2
    assert result["failures"] == {"TimeoutError": 1}
    assert len(result["latencies_ms"]) == 3  # the call that raised has no latency
    # "fast" returns rows 1..3: two of the three wanted; "boom" found nothing; "short" one
    assert result["quality"] == pytest.approx((2 / 3 + 0 + 1 / 3 + 2 / 3) / 4)
    assert result["quality"] == pytest.approx(5 / 12)
    assert result["min_quality"] == 0.0
    assert result["task_quality"] == pytest.approx(2 / 3)  # q1 unscored, boom 0, short and q2 1


def test_a_query_that_raises_stays_unscored_when_the_judge_would_not_score_it():
    def only_first(_variant, i, rows):
        return None if i == 1 else len(rows) / 3

    result = harness.query_pass(FakeStore(), "slow", ["q1", "boom"], 3, only_first, expect=None)
    assert (result["quality"], result["min_quality"], result["errors"]) == (1.0, 1.0, 1)


def test_a_pass_tells_the_store_its_variant_once_before_any_query_is_timed():
    store = FakeStore()
    harness.query_pass(store, "slow", ["q1", "q2"], 3, overlap, expect=None)
    assert store.events == ["use slow q1 3"]


def test_a_pass_with_nothing_to_score_reports_none_not_zero():
    result = harness.query_pass(FakeStore(), "slow", ["q"], 3, lambda *_: None, expect=None)
    assert (result["quality"], result["min_quality"], result["task_quality"]) == (None, None, None)


def test_run_writes_build_latency_and_floor_rows_and_drops_the_warm_up(tmp_path):
    store = FakeStore()
    path = harness.run(tmp_path / "out" / "vectors__T.jsonl", {"size": "T"}, [store], None,
                       ["q1", "q2"], 3, overlap, builds=2, rounds=3, expect=3)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert (store.dropped, store.built) == (2, 2)
    kinds = [r["kind"] for r in rows]
    assert kinds.count("build") == 2
    assert kinds.count("latency") == 6  # 3 measured rounds x 2 variants; round 0 is not kept
    assert kinds.count("floor") == 3
    assert sorted({r["round"] for r in rows if r["kind"] == "latency"}) == [1, 2, 3]
    build = rows[0]
    assert build["build_s"] < 0  # the 1000 s the store spent settling is taken off the build time
    assert build["phases"] == {"load_s": 0.25}
    assert build["quality"] == {"fast": pytest.approx(2 / 3), "slow": 1.0}
    assert all("load1" in r and r["size"] == "T" for r in rows)
    assert len(next(r for r in rows if r["kind"] == "floor")["latencies_ms"]) == 200


def test_a_build_starts_fresh_and_is_read_right_after_it_returns_and_again_once_settled(tmp_path):
    store = FakeStore(fresh_s=0.3)
    path = harness.run(tmp_path / "vectors__T.jsonl", {"size": "T"}, [store], None, ["q1"], 3,
                       overlap, builds=1, rounds=0)
    (build,) = [json.loads(line) for line in path.read_text().splitlines()]
    # the build's own steps; the warm-up pass that follows asks for both variants again
    assert store.events[:10] == ["fresh", "drop", "build", "info", "size", "use fast q1 3",
                                 "use slow q1 3", "settle", "size", "info"]
    assert build["build_s"] < -999.7  # the 0.3 s fresh start is outside the timed region
    assert (build["info_first"], build["bytes_first"]) == (
        {"index": "pretend", "segments": 1}, {"allocated": 1000, "apparent": 100})
    assert build["bytes"] == {"allocated": 2000, "apparent": 100, "settle_wait_s": 3.0}
    assert build["info"] == {"index": "pretend", "segments": 2}


def test_rotating_nothing_gives_nothing():
    assert harness.rotate([], 3) == []


def test_every_row_names_the_code_that_wrote_it_and_the_row_format(tmp_path):
    path = harness.run(tmp_path / "vectors__T.jsonl", {"size": "T"}, [FakeStore()], None,
                       ["q1"], 3, overlap, builds=1, rounds=1)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["build", "latency", "latency", "floor"]
    assert {(r["commit"], r["code"], r["format"]) for r in rows} == {("abc1234", "c0de", 2)}


def test_the_search_settings_of_a_store_rotate_with_the_rounds(tmp_path):
    store = FakeStore()
    path = harness.run(tmp_path / "vectors__T.jsonl", {"size": "T"}, [store], None, ["q1"], 3,
                       overlap, builds=1, rounds=2)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    # round 0 (warm-up, not kept) runs fast then slow, round 1 slow then fast, round 2 fast
    assert [(r["round"], r["variant"]) for r in rows if r["kind"] == "latency"] == [
        (1, "slow"), (1, "fast"), (2, "fast"), (2, "slow")]
    rounds = [e for e in store.events if e.startswith("use")][2:]  # after the build's checks
    assert rounds == ["use fast q1 3", "use slow q1 3", "use slow q1 3", "use fast q1 3",
                      "use fast q1 3", "use slow q1 3"]


def test_three_search_settings_take_turns_at_going_first(tmp_path):
    # Two settings cannot tell a rotation from a reversal; three can.
    store = FakeStore()
    store.variants = ("a", "b", "c")
    path = harness.run(tmp_path / "vectors__T.jsonl", {"size": "T"}, [store], None, ["q1"], 3,
                       overlap, builds=1, rounds=3)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["round"], r["variant"]) for r in rows if r["kind"] == "latency"] == [
        (1, "b"), (1, "c"), (1, "a"), (2, "c"), (2, "a"), (2, "b"), (3, "a"), (3, "b"), (3, "c")]


def test_a_build_row_keeps_the_load_read_just_before_the_build(tmp_path, monkeypatch):
    store = FakeStore()
    # The load is 1.0 until the store has built and 11.0 after, so the two readings differ.
    monkeypatch.setattr(harness.os, "getloadavg", lambda: (1.0 + 10 * store.built, 0.0, 0.0))
    path = harness.run(tmp_path / "vectors__T.jsonl", {"size": "T"}, [store], None, ["q1"], 3,
                       overlap, builds=1, rounds=0)
    (build,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert (build["load1_before"], build["load1"]) == (1.0, 11.0)

"""The two runners: refusing uncommitted code outside a trial, and the timed loop's
rows (the storage benchmark's layout plus the machine's noise)."""

import json
import types

import pytest

from lrr.bench import harness
from lrr.bench.summary import summarise_file
from lrr.next import common
from lrr.next.pg_bm25 import catalogue, pg, quality, timing
from lrr.next.pg_bm25.settings import LOCK_KEY


def test_uncommitted_code_is_refused_unless_the_rows_go_to_a_trial_folder():
    with pytest.raises(SystemExit, match="uncommitted"):
        quality.require_clean({}, commit=lambda: "abc1234+dirty")
    assert quality.require_clean({"LRR_NEXT_RESULTS": "/tmp/x"},
                                 commit=lambda: "abc1234+dirty") == "abc1234+dirty"
    assert quality.require_clean({}, commit=lambda: "abc1234") == "abc1234"


def test_the_fts5_file_goes_to_the_trial_folder_in_a_trial(tmp_path):
    assert catalogue.store_dir("S", {"LRR_NEXT_RESULTS": str(tmp_path)}) == tmp_path / "index/S"
    assert catalogue.store_dir("L", {}).parts[-5:] == ("data", "index", "next", "pg_bm25", "L")


class Store:
    name = "fake"
    variants = ("v",)

    def fresh(self):
        pass

    def drop(self):
        pass

    def build(self, _data):
        return {"load_s": 0.5}

    def settle(self):
        return {}

    def use_variant(self, *_):
        pass

    def search(self, query, k, variant):
        return [0, 1] if query == "hit" else []

    def size_bytes(self):
        return {"allocated": 4096, "apparent": 4096}

    def info(self):
        return {"index": "toy"}

    def floor(self):
        pass


def test_every_timed_row_records_load_and_the_cpu_share_of_other_processes(tmp_path):
    base = {"size": "S", "rows": 2, "code": "aaaa111111", "commit": "abc1234"}
    path = tmp_path / "lexical__S.jsonl"

    def judge(_v, i, rows):
        return float(bool(rows)) if i == 0 else None

    timing.run_timed(path, base, [Store()], None, ["hit", "miss"], 30, judge, builds=2,
                     rounds=2, sample=lambda: 0.25)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds == ["build", "build", "latency", "floor", "latency", "floor", "after_rounds"]
    assert all(r["cpu_other"] == 0.25 and isinstance(r["load1"], float) for r in rows)
    assert rows[0]["cpu_other_before"] == 0.25
    assert rows[0]["quality"] == {"v": 1.0}
    assert all(r["format"] == 2 and r["code"] == "aaaa111111" for r in rows)
    table = summarise_file(path)
    assert [(t["store"], t["variant"], t["builds"], t["rounds"], t["quality"], t["errors"])
            for t in table] == [("fake", "v", 2, 2, 1.0, 0)]


def test_a_timed_run_refuses_dirty_code_under_the_repository_results(monkeypatch):
    base = {"code": "aaaa111111+dirty.0", "commit": "abc1234+dirty"}
    path = common.REPO_RESULTS / "raw" / "next" / "pg_bm25" / "never__S.jsonl"
    with pytest.raises(ValueError, match="uncommitted"):
        timing.run_timed(path, base, [], None, [], 30, lambda *_: None, 0, 0)
    assert not path.exists()


def test_a_question_limit_is_refused_outside_a_trial_folder():
    with pytest.raises(SystemExit, match="--limit"):
        quality.require_clean({}, limit=12, commit=lambda: "abc1234")
    assert quality.require_clean({"LRR_NEXT_RESULTS": "/tmp/x"}, limit=12,
                                 commit=lambda: "abc1234") == "abc1234"


class Locking:
    def __init__(self, granted):
        self.granted, self.sent, self.closed = granted, [], False

    def execute(self, query, params=None):
        self.sent.append((query, params))
        return types.SimpleNamespace(fetchone=lambda: (self.granted,))

    def close(self):
        self.closed = True


def test_a_second_command_is_refused_while_one_holds_the_servers():
    held = {"textsearch": Locking(True), "paradedb": Locking(True)}
    with pg.exclusive(held.__getitem__):
        assert all(c.sent == [("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,))]
                   for c in held.values())
        assert not any(c.closed for c in held.values())
    assert all(c.closed for c in held.values())
    busy = {"textsearch": Locking(True), "paradedb": Locking(False)}
    with pytest.raises(SystemExit, match="another pg_bm25 command"), \
            pg.exclusive(busy.__getitem__):
        raise AssertionError("the body ran without the lock")
    assert all(c.closed for c in busy.values())


def test_the_timed_loop_keeps_the_harness_rows_and_order(tmp_path, monkeypatch):
    base = {"size": "S", "rows": 2, "code": "aaaa111111", "commit": "abc1234"}
    monkeypatch.setattr(harness, "versions", lambda: {"code": "aaaa111111",
                                                      "commit": "abc1234"})

    def judge(_v, i, rows):
        return float(bool(rows)) if i == 0 else None

    def shape(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return [(r["kind"], r["store"], r.get("variant"), r.get("round"), r.get("repeat"),
                 r.get("quality"), r.get("errors"), r["format"], r["code"]) for r in rows
                if r["kind"] != "after_rounds"]

    args = ([Store(), Store()], None, ["hit", "miss"], 30, judge)
    ours = timing.run_timed(tmp_path / "ours__S.jsonl", base, *args, builds=2, rounds=2,
                            sample=lambda: 0.0)
    theirs = harness.run(tmp_path / "theirs__S.jsonl", base, *args, builds=2, rounds=2)
    assert shape(ours) == shape(theirs)
    assert len(shape(ours)) == 2 * 2 + 2 * 2 + 2 * 2

"""The interleaved latency measurement, driven by a fake clock and fake retrievers."""

import json
import sys

import pytest

from lrr.retrieval import latency
from lrr.retrieval.methods import Retrieved


def question(qid: str, kind: str, evidence=(("x",),)) -> dict:
    return {"id": qid, "type": kind, "subtype": f"{kind}-sub", "question": f"q {qid}",
            "evidence": [list(g) for g in evidence]}


QUESTIONS = [question(f"A{i}", "a") for i in range(1, 6)] + [
    question("B1", "b"), question("B2", "b"), question("U1", "u", evidence=())]


def test_the_sample_is_seeded_stratified_and_answerable_only():
    picked = latency.sample(QUESTIONS, per_type=3, seed=1)
    assert [q["id"] for q in picked] == ["A1", "A2", "A5", "B1", "B2"]
    assert latency.sample(QUESTIONS, per_type=3, seed=1) == picked
    assert [q["id"] for q in latency.sample(QUESTIONS, per_type=3, seed=2)] != [
        q["id"] for q in picked]


def test_musique_is_stratified_by_hop_count_because_it_has_one_type():
    assert latency.stratum(question("M1", "multi-hop"), "musique") == "multi-hop-sub"
    assert latency.stratum(question("F1", "factoid"), "vault-S") == "factoid"


def test_the_method_order_rotates_with_the_question_and_the_round():
    names = ["a", "b", "c"]
    assert latency.method_order(names, question=0, round_=0) == ["a", "b", "c"]
    assert latency.method_order(names, question=1, round_=0) == ["b", "c", "a"]
    assert latency.method_order(names, question=2, round_=2) == ["b", "c", "a"]


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def fake_retrievers(clock: FakeClock, calls: list):
    def costing(name: str, ms: float):
        def retrieve(_index, text, k=5, depth=10):
            calls.append((name, text))
            if name == "broken" and text == "q B1":
                raise KeyError("no such note")
            clock.now += ms / 1000
            return Retrieved([], [])
        return retrieve
    return {"fast": costing("fast", 1.0), "slow": costing("slow", 4.0),
            "broken": costing("broken", 2.5)}


def test_one_round_asks_every_method_every_question_in_rotated_order():
    clock, calls = FakeClock(), []
    picked = [question("A1", "a"), question("B1", "b")]
    result = latency.measure_round(None, fake_retrievers(clock, calls), picked, 1, clock)
    assert calls == [("slow", "q A1"), ("broken", "q A1"), ("fast", "q A1"),
                     ("broken", "q B1"), ("fast", "q B1"), ("slow", "q B1")]
    assert result["fast"] == {"latencies_ms": [1.0, 1.0], "errors": 0, "failures": {}}
    assert result["slow"]["latencies_ms"] == [4.0, 4.0]
    assert result["broken"] == {"latencies_ms": [2.5, None], "errors": 1,
                                "failures": {"KeyError": 1}}


def test_the_warm_up_round_is_run_and_thrown_away(tmp_path):
    clock, calls = FakeClock(), []
    loads = iter([1.0, 2.0, 3.0])
    path = tmp_path / "raw" / "toy__fake.jsonl"
    rows = latency.measure(path, None, fake_retrievers(clock, calls), [question("A1", "a")],
                           rounds=2, base={"corpus": "toy", "commit": "abc"}, clock=clock,
                           stamp=lambda: {"at": "T", "load1": next(loads)})
    assert len(calls) == 3 * 3  # three rounds of three methods, one question
    assert [(r["round"], r["method"]) for r in rows] == [
        (1, "fast"), (1, "slow"), (1, "broken"), (2, "fast"), (2, "slow"), (2, "broken")]
    assert rows[0] == {"corpus": "toy", "commit": "abc", "method": "fast", "round": 1,
                       "ids": ["A1"], "latencies_ms": [1.0], "errors": 0, "failures": {},
                       "at": "T", "load1": 2.0}
    assert [json.loads(line) for line in path.read_text().splitlines()] == rows


def row(method: str, round_: int, latencies: list, load1: float, errors: int = 0) -> dict:
    return {"corpus": "toy", "embedder": "fake", "method": method, "round": round_,
            "latencies_ms": latencies, "errors": errors, "load1": load1}


def test_round_statistics_take_the_median_round_and_keep_the_fastest_and_slowest():
    rows = [row("dense", 1, [10.0, 20.0, 30.0], 2.0), row("dense", 2, [12.0, 14.0, None], 3.5,
                                                          errors=1),
            row("dense", 3, [40.0, 50.0, 60.0], 1.5), row("bm25", 1, [1.0, 3.0], 2.0)]
    stats = {s["method"]: s for s in latency.round_stats(rows)}
    assert stats["dense"] == {
        "corpus": "toy", "embedder": "fake", "method": "dense", "rounds": 3,
        "queries_per_round": 3, "p50_ms": 20.0, "p50_ms_min": 13.0, "p50_ms_max": 50.0,
        "p95_ms": 29.0, "errors": 1, "load1_min": 1.5, "load1_max": 3.5}
    assert (stats["bm25"]["p50_ms"], stats["bm25"]["rounds"]) == (2.0, 1)


@pytest.fixture
def command(tmp_path, monkeypatch):
    """`latency.main` wired to fake questions, index and retrievers."""
    from lrr import run_retrieval
    from lrr.retrieval import index as index_module

    clock, calls = FakeClock(), []
    monkeypatch.setattr(latency, "OUT", tmp_path)
    monkeypatch.setattr(latency, "load_questions", lambda _c: QUESTIONS)
    monkeypatch.setattr(latency, "questions_sha", lambda _c: "abc")
    monkeypatch.setattr(latency, "versions", lambda: {"commit": "a646d72", "code": "c0de"})
    monkeypatch.setattr(index_module, "build_index", lambda *_a, **_k: "index")
    retrievers = fake_retrievers(clock, calls)
    monkeypatch.setattr(run_retrieval, "registry", lambda _c, _e: {
        name: (lambda fn=fn: fn) for name, fn in retrievers.items()})

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["latency", *args])
        latency.main()

    return run


def test_the_command_writes_one_file_per_corpus_and_embedder(command, tmp_path, capsys):
    command("--corpus", "vault-S", "--embedder", "fake", "--rounds", "1", "--per-type", "1",
            "--methods", "fast", "slow")
    rows = [json.loads(line) for line in (tmp_path / "vault-S__fake.jsonl").open()]
    assert [r["method"] for r in rows] == ["fast", "slow"]
    assert {k: rows[0][k] for k in ("corpus", "embedder", "seed", "per_type", "chunk",
                                     "questions_sha", "commit", "code")} == {
        "corpus": "vault-S", "embedder": "fake", "seed": latency.SEED, "per_type": 1,
        "chunk": [256, 32], "questions_sha": "abc", "commit": "a646d72", "code": "c0de"}
    assert len(rows[0]["ids"]) == 2  # one of type a, one of type b
    assert capsys.readouterr().out.splitlines()[-2].startswith("fast")


def test_an_unknown_method_name_is_refused(command):
    with pytest.raises(ValueError, match="unknown method 'dense'; known methods: fast, slow, broken"):
        command("--corpus", "vault-S", "--methods", "dense")


def test_an_unknown_corpus_is_refused_before_anything_is_built(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["latency", "--corpus", "vault-Q"])
    with pytest.raises(ValueError, match="unknown corpus 'vault-Q'"):
        latency.main()

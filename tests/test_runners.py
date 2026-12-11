import argparse
import asyncio
import sys
from types import SimpleNamespace

import pytest
from toy import FakeAsk

from lrr import run_generation as rg
from lrr import run_retrieval
from lrr.arms import simple
from lrr.retrieval import methods
from lrr.retrieval.methods import Retrieved
from lrr.store import read_rows

QUESTIONS = [
    {"id": "Q1", "type": "factoid", "subtype": "x", "question": "kiwi", "answer": ["Beta"],
     "answer_kind": "entity", "evidence": [["Beta"]]},
    {"id": "Q2", "type": "multi-hop", "subtype": "x", "question": "mango", "answer": ["Gamma"],
     "answer_kind": "entity", "evidence": [["Gamma"], ["Delta"]]},
    {"id": "Q3", "type": "unanswerable", "subtype": "x", "question": "Alpha", "answer": [],
     "answer_kind": "none", "evidence": []},
]


def test_score_reports_every_cutoff():
    scored = run_retrieval.score(Retrieved(["Gamma", "Beta", "Delta"], []), [["Gamma"], ["Delta"]])
    assert scored["mrr"] == 1.0
    assert (scored["recall@1"], scored["recall@3"]) == (0.5, 1.0)
    assert (scored["complete@1"], scored["complete@3"]) == (0.0, 1.0)
    assert set(scored) == {"mrr"} | {f"{m}@{k}" for m in ("recall", "complete", "ndcg")
                                     for k in (1, 3, 5, 10)}


def test_graph_methods_are_offered_only_for_a_vault():
    assert "graph_ppr" in run_retrieval.registry("vault-S", "bge-base")
    assert sorted(run_retrieval.registry("musique", "bge-base")) == [
        "bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_p80", "parent_doc"]


STAMP = {"at": "2026-12-09T10:00:00+00:00", "load1": 2.5}
PROVENANCE = {"chunk": [256, 32], "child": [64, 16], "questions_sha": "abc",
              "commit": "a646d72"}


def test_the_retrieval_run_writes_one_row_per_answerable_question(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path)
    monkeypatch.setattr(run_retrieval, "stamp", lambda: STAMP)
    # Warm-up, Q1 and Q2 each read the clock twice.
    ticks = iter([1.0, 1.25, 2.0, 2.5, 3.0, 3.75])
    monkeypatch.setattr(methods, "time", SimpleNamespace(perf_counter=ticks.__next__))
    rows = run_retrieval.run(bench.index, "bm25", methods.bm25, QUESTIONS, "fake", PROVENANCE)
    written = read_rows(tmp_path / "results" / "raw" / "retrieval" / "toy__bm25__fake.jsonl")
    assert [r["id"] for r in written] == ["Q1", "Q2"]
    assert written[0]["docs"] == ["Beta", "Alpha"]
    assert written[0]["recall@5"] == 1.0
    assert written[1]["recall@5"] == 0.5  # Gamma mentions mango, Delta does not
    assert (written[0]["seconds"], written[1]["seconds"]) == (0.5, 0.75)
    # o200k tokens of '[Beta]\n...' (41) plus '[Alpha]\n...' (46); '[Gamma]\n...' is 35
    assert (written[0]["context_tokens"], written[1]["context_tokens"]) == (87, 35)
    assert (written[0]["type"], written[1]["type"]) == ("factoid", "multi-hop")
    assert written[1]["context_docs"] == ["Gamma"]
    assert (written[1]["shown_recall@5"], written[1]["shown_complete@5"]) == (0.5, 0.0)
    assert {k: written[1][k] for k in [*STAMP, *PROVENANCE]} == {**STAMP, **PROVENANCE}
    assert rows == written


def test_a_method_that_does_not_say_which_notes_it_showed_is_refused(bench, tmp_path,
                                                                    monkeypatch):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path)

    def anonymous(_index, _question, k=5, depth=10):
        return Retrieved(["Beta"], ["[Beta]\nsome text"])

    with pytest.raises(ValueError, match="anonymous: 1 contexts but 0 context documents"):
        run_retrieval.run(bench.index, "anonymous", anonymous, QUESTIONS, "fake")


def test_the_retrieval_command_prints_a_summary_per_method(bench, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path)
    monkeypatch.setattr(run_retrieval, "build_index", lambda *_a, **_k: bench.index)
    monkeypatch.setattr(run_retrieval, "load_questions", lambda _c: QUESTIONS)
    monkeypatch.setattr(run_retrieval, "questions_sha", lambda _c: "abc")
    monkeypatch.setattr(run_retrieval, "versions",
                        lambda: {"commit": "a646d72+dirty", "code": "c0de+dirty.1"})
    monkeypatch.setattr(sys, "argv", ["run_retrieval", "--corpus", "vault-toy", "--methods",
                                      "bm25", "dense"])
    run_retrieval.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "vault-toy: 4 docs, 4 chunks"
    assert lines[1].startswith("bm25") and "n=2 recall@5=0.750" in lines[1]
    assert lines[2].startswith("dense")
    row = read_rows(tmp_path / "results" / "raw" / "retrieval" / "toy__dense__bge-base.jsonl")[0]
    assert {k: row[k] for k in PROVENANCE} == {
        "chunk": [256, 32], "child": [64, 16], "questions_sha": "abc", "commit": "a646d72+dirty"}
    assert row["code"] == "c0de+dirty.1"


def args(**changes) -> argparse.Namespace:
    base = {"corpus": "toy", "embedder": "fake", "arms": ["bm25"], "repeats": 2, "limit": 0,
            "ids": None, "concurrency": 2, "max_usd": 1.0, "partial_graph": False}
    return argparse.Namespace(**{**base, **changes})


@pytest.fixture
def generation(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "OUT", tmp_path)
    monkeypatch.setattr(rg, "build_index", lambda *_a, **_k: bench.index)
    monkeypatch.setattr(rg, "load_questions", lambda _c: QUESTIONS)
    monkeypatch.setattr(simple, "ask", FakeAsk("ANSWER: Beta"))
    return tmp_path


def test_the_generation_run_writes_a_file_per_arm_and_repeat(generation, capsys):
    asyncio.run(rg.main_async(args()))
    for repeat in (0, 1):
        rows = read_rows(generation / f"toy__bm25__r{repeat}.jsonl")
        assert sorted(r["id"] for r in rows) == ["Q1", "Q2", "Q3"]
        assert {r["id"]: r["em"] for r in rows} == {"Q1": 1.0, "Q2": 0.0, "Q3": 0.0}
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "already spent $0.0000 of $1.00"
    assert out[1].startswith("bm25             r0 {'ran': 3, 'errors': 0")
    assert "em=0.333 spent=$0.0060" in out[1]
    assert "spent=$0.0120" in out[2]
    assert len(read_rows(generation / "contexts__toy.jsonl")) == 4  # each chunk stored once


def test_the_generation_run_can_be_limited_to_named_questions(generation):
    asyncio.run(rg.main_async(args(ids=["Q2"], repeats=1)))
    assert [r["id"] for r in read_rows(generation / "toy__bm25__r0.jsonl")] == ["Q2"]


def test_a_cap_below_one_question_s_reservation_starts_nothing(generation, capsys):
    asyncio.run(rg.main_async(args(ids=["Q2"], repeats=1, max_usd=0.001)))
    assert read_rows(generation / "toy__bm25__r0.jsonl") == []
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "already spent $0.0000 of $0.0010"
    assert "{'ran': 0, 'errors': 0, 'skipped_budget': 1, 'already': 0}" in out[1]
    assert out[2].startswith("Stopped at the spend cap of $0.0010: 1 answer not started (one "
                             "per question and repeat). Skipped: bm25 1.")

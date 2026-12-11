"""Whether a summary line covers every question its run was meant to ask (R1), and
which code wrote it (R6)."""

import asyncio
import json

import pytest
from toy import FakeAsk

from lrr import run_generation as rg
from lrr import summary, summary_generation, summary_judge
from lrr.arms import simple
from lrr.arms.base import Outcome
from lrr.budget import Budget, Estimate
from lrr.corpus import load_questions
from lrr.judge_rows import answerable_ids, merge
from lrr.llm import Call
from lrr.store import ContextStore, append_row, read_rows

TOY = [
    {"id": "Q1", "type": "factoid", "subtype": "x", "question": "kiwi", "answer": ["Beta"],
     "answer_kind": "entity", "evidence": [["Beta"]]},
    {"id": "Q2", "type": "factoid", "subtype": "x", "question": "mango", "answer": ["Gamma"],
     "answer_kind": "entity", "evidence": [["Gamma"]]},
    {"id": "Q3", "type": "unanswerable", "subtype": "x", "question": "Alpha", "answer": [],
     "answer_kind": "none", "evidence": []},
]


@pytest.fixture
def raw(tmp_path, monkeypatch):
    for module in (summary, summary_generation, summary_judge):
        monkeypatch.setattr(module, "RAW", tmp_path / "raw", raising=False)
        monkeypatch.setattr(module, "OUT", tmp_path / "summary", raising=False)
    monkeypatch.setattr(rg, "OUT", tmp_path / "raw" / "generation")
    real = load_questions
    monkeypatch.setattr(summary_generation, "load_questions",
                        lambda corpus: TOY if corpus == "toy" else real(corpus))
    return tmp_path / "raw"


def table(builds=None):
    rows = summary_generation.generation_table(summary_generation.load_generation(), builds or {})
    return {(r["corpus"], r["arm"], r["questions"]): r for r in rows}


def answered(i, corpus="vault-S", arm="dense", **more):
    """A good generation row as lrr.run_generation writes it, with the fields read here."""
    q = {q["id"]: q for q in (TOY if corpus == "toy" else load_questions(corpus))}[i]
    return {"corpus": corpus, "arm": arm, "id": i, "type": q["type"], "subtype": q["subtype"],
            "answer_kind": q["answer_kind"], "em": 1.0, "f1": 1.0, "abstained": 0.0,
            "parsed": True, "usd": 0.01, "calls": [], "context_ids": ["c1"], "context_tokens": 50,
            "ranked": True, "truncated": False,
            "reply": "ANSWER: x", "total_s": 1.0, "llm_s": 0.5, "trace": {}, **more}


def write(raw, corpus, arm, repeat, rows):
    for row in rows:
        append_row(raw / "generation" / f"{corpus}__{arm}__r{repeat}.jsonl", row)


def test_an_arm_cut_short_by_the_spend_cap_is_not_complete(raw, bench):
    async def costly(_bench, _q):
        return Outcome("ANSWER: Beta", calls=[Call("answer", "fake", 1, 0, 0, 1, 0.1, 0.6)])

    stamp = {"limit": 0, "commit": "abc1234", "code": "0123456789"}
    asyncio.run(rg.run_arm(bench, "dense", costly, TOY, 0, ContextStore(raw / "c.jsonl"),
                           Budget(1.0), 1, Estimate(0.6), stamp))
    line = table()["toy", "dense", "answerable"]
    assert (line["n"], line["planned"], line["complete"]) == (1, 2, False)
    # resumed under a larger cap, the arm is whole
    asyncio.run(rg.run_arm(bench, "dense", costly, TOY, 0, ContextStore(raw / "c.jsonl"),
                           Budget(10.0), 1, Estimate(0.6), stamp))
    lines = table()
    assert [(lines["toy", "dense", kind]["n"], lines["toy", "dense", kind]["planned"],
             lines["toy", "dense", kind]["complete"]) for kind in ("answerable", "unanswerable")
            ] == [(2, 2, True), (1, 1, True)]


def test_rows_written_with_a_limit_are_measured_against_that_sample(raw):
    sample = rg.pick_questions("vault-S", 10, None)
    ids = [q["id"] for q in sample if q["answer_kind"] != "none"]
    write(raw, "vault-S", "dense", 0, [answered(i, limit=10) for i in ids[:-1]])
    line = table()["vault-S", "dense", "answerable"]
    assert (line["n"], line["planned"], line["complete"]) == (7, 8, False)
    write(raw, "vault-S", "dense", 0, [answered(ids[-1], limit=10)])
    line = table()["vault-S", "dense", "answerable"]
    assert (line["n"], line["planned"], line["complete"]) == (8, 8, True)
    kinds = table()
    assert kinds["vault-S", "dense", "factoid"]["planned"] == 2


def test_a_row_with_no_limit_was_meant_for_the_whole_question_file(raw):
    write(raw, "vault-S", "dense", 0, [answered("F001", limit=10), answered("F002")])
    line = table()["vault-S", "dense", "answerable"]
    assert (line["n"], line["planned"], line["complete"]) == (2, 160, False)
    assert table()["vault-S", "dense", "factoid"]["planned"] == 40


def test_rows_written_for_named_ids_are_measured_against_those_ids(raw):
    write(raw, "vault-S", "dense", 0, [answered("F001", limit=0, ids=["F001", "F002"])])
    line = table()["vault-S", "dense", "answerable"]
    assert (line["n"], line["planned"], line["complete"]) == (1, 2, False)


def test_every_repeat_that_exists_must_hold_every_planned_question(raw):
    write(raw, "toy", "dense", 0, [answered(i, "toy", limit=0) for i in ("Q1", "Q2", "Q3")])
    write(raw, "toy", "dense", 1, [answered("Q1", "toy", limit=0)])
    write(raw, "toy", "dense", 1, [answered("Q2", "toy", limit=0) | {
        "error": "CancelledError", "interrupted": True}])
    assert table()["toy", "dense", "answerable"]["complete"] is False
    # a failed question has a row: it counts as asked, and as wrong until a rerun answers it
    write(raw, "toy", "dense", 1, [answered("Q2", "toy", limit=0) | {"error": "TimeoutError"}])
    write(raw, "toy", "dense", 1, [answered("Q3", "toy", limit=0)])
    assert table()["toy", "dense", "answerable"]["complete"] is True


def test_a_group_planned_but_never_reached_still_gets_a_line(raw):
    sample = rg.pick_questions("vault-S", 10, None)
    first_unanswerable = next(q["id"] for q in sample if q["answer_kind"] == "none")
    write(raw, "vault-S", "bm25", 0, [answered(first_unanswerable, arm="bm25", limit=10,
                                               code="abc")])
    lines = table()
    # with no row and no plan record, a line names the code that wrote the arm's other rows
    assert {lines["vault-S", "bm25", kind]["code"] for kind in ("answerable", "factoid")} == {"abc"}
    assert {kind: (lines["vault-S", "bm25", kind]["n"], lines["vault-S", "bm25", kind]["planned"],
                   lines["vault-S", "bm25", kind]["complete"])
            for kind in ("answerable", "factoid", "link-following", "unanswerable")} == {
        "answerable": (0, 8, False), "factoid": (0, 2, False),
        "link-following": (0, 2, False), "unanswerable": (1, 2, False)}
    assert (lines["vault-S", "bm25", "answerable"]["em"],
            lines["vault-S", "bm25", "answerable"]["usd_per_question"]) == (None, None)


@pytest.fixture
def offline(raw, bench, monkeypatch):
    """lrr.run_generation.main on the toy bench: no index build, no model, no git."""
    monkeypatch.setattr(rg, "build_index", lambda *_a, **_k: bench.index)
    monkeypatch.setattr(rg, "load_questions", lambda _corpus: TOY)
    monkeypatch.setattr(rg, "versions", lambda: {"commit": "abc1234", "code": "0123456789"})
    monkeypatch.setattr(simple, "ask", FakeAsk("ANSWER: Beta"))
    return raw


def run_main(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["run_generation", "--corpus", "toy", *argv])
    try:
        rg.main()
    except SystemExit as stop:
        return stop.code
    return 0


def test_an_arm_the_cap_kept_from_writing_any_row_still_gets_its_lines(offline, monkeypatch):
    assert run_main(monkeypatch, "--repeats", "1", "--arms", "closed_book", "bm25",
                    "--max-usd", "0") == 3
    assert not list((offline / "generation").glob("*__r*.jsonl"))
    lines = table()
    assert sorted((arm, kind, line["n"], line["planned"], line["complete"])
                  for (_, arm, kind), line in lines.items()) == [
        ("bm25", "answerable", 0, 2, False), ("bm25", "factoid", 0, 2, False),
        ("bm25", "unanswerable", 0, 1, False), ("closed_book", "answerable", 0, 2, False),
        ("closed_book", "factoid", 0, 2, False), ("closed_book", "unanswerable", 0, 1, False)]
    # no row stands behind these lines, so they name the code of the run that planned them
    assert {line["code"] for line in lines.values()} == {"0123456789"}


def test_a_repeat_planned_but_never_started_is_not_complete(offline, monkeypatch):
    assert run_main(monkeypatch, "--repeats", "1", "--arms", "closed_book", "--max-usd", "1") == 0
    assert table()["toy", "closed_book", "answerable"]["complete"] is True
    # a second invocation asks for two repeats; the cap stops it before repeat 1 starts
    assert run_main(monkeypatch, "--repeats", "2", "--arms", "closed_book",
                    "--max-usd", "0.006") == 3
    line = table()["toy", "closed_book", "answerable"]
    assert (line["repeats"], line["n"], line["planned"], line["complete"]) == (1, 2, 2, False)


def test_the_code_column_names_every_version_behind_a_line(raw):
    write(raw, "toy", "dense", 0, [answered("Q1", "toy", code="aaa"),
                                   answered("Q2", "toy", code="bbb"),
                                   answered("Q3", "toy")])
    lines = table()
    assert lines["toy", "dense", "answerable"]["code"] == "aaa|bbb"
    assert lines["toy", "dense", "factoid"]["code"] == "aaa|bbb"
    assert lines["toy", "dense", "unanswerable"]["code"] == "unrecorded"


def test_a_line_with_rows_names_their_code_and_not_the_code_of_a_later_plan(raw):
    write(raw, "toy", "dense", 0, [answered("Q1", "toy", code="aaa"),
                                   answered("Q2", "toy", code="aaa")])
    plans = raw / "generation" / "plans" / "invocations.jsonl"
    plans.parent.mkdir(parents=True)
    plans.write_text(json.dumps({"corpus": "toy", "arm": "dense", "repeats": 1, "limit": 0,
                                 "commit": "c2", "code": "bbb"}) + "\n", encoding="utf-8")
    lines = table()
    assert lines["toy", "dense", "answerable"]["code"] == "aaa"
    # Q3 was planned and has no row: only the plan can say which code meant to ask it
    assert lines["toy", "dense", "unanswerable"]["code"] == "bbb"


def test_the_order_of_rows_in_a_file_does_not_change_the_tables(raw):
    rows = [answered("Q1", "toy", em=0.0), answered("Q2", "toy") | {"error": "TimeoutError"},
            answered("Q2", "toy", em=0.0, usd=0.02), answered("Q3", "toy"),
            answered("Q1", "toy", em=1.0) | {"error": "CancelledError", "interrupted": True}]
    write(raw, "toy", "dense", 0, rows)
    write(raw, "toy", "dense", 1, rows[2:])
    first = table()
    for repeat in (0, 1):
        path = raw / "generation" / f"toy__dense__r{repeat}.jsonl"
        reversed_rows = read_rows(path)[::-1]
        path.unlink()
        write(raw, "toy", "dense", repeat, reversed_rows)
    assert table() == first  # the same lines, each with the same values
    assert first["toy", "dense", "answerable"]["em"] == 0.0  # Q1 and Q2 wrong in every repeat


def test_judge_attempts_merge_to_the_same_row_in_any_order():
    attempts = [
        {"id": "Q1", "scores": {"faithfulness": None}, "errors": {"faithfulness": "E"},
         "usd": 0.001, "limit": 0},
        {"id": "Q1", "scores": {"faithfulness": 0.5, "answer_accuracy": None}, "errors": {},
         "usd": 0.002, "limit": 40},
        {"id": "Q1", "scores": {}, "errors": {}, "interrupted": "CancelledError", "usd": 0.004},
    ]
    keep = ("scores", "errors", "attempts", "gave_up", "plans", "interrupted")
    forward, backward = merge(attempts)["Q1"], merge(attempts[::-1])["Q1"]
    assert {k: forward[k] for k in keep} == {k: backward[k] for k in keep}
    assert forward["usd"] == pytest.approx(backward["usd"]) == pytest.approx(0.007)
    assert forward["scores"] == {"faithfulness": 0.5, "answer_accuracy": None}


def judged(raw, corpus, arm, i, judge="gpt-5.4-nano", **more):
    append_row(raw / "judge" / f"{corpus}__{arm}__r0__{judge}.jsonl", {
        "id": i, "type": "factoid", "errors": {}, "usd": 0.001, **more})


def ragas(raw):
    rows = summary_judge.ragas_table(summary_judge.load_judged())
    return {(r["arm"], r["judge"], r["metric"]): r for r in rows}


def test_a_judge_run_cut_short_by_its_cap_is_not_complete(raw):
    write(raw, "toy", "dense", 0, [answered(i, "toy") for i in ("Q1", "Q2", "Q3")])
    judged(raw, "toy", "dense", "Q1", scores={"answer_accuracy": 1.0, "faithfulness": 1.0},
           limit=0, long_context_sample=40)
    line = ragas(raw)["dense", "gpt-5.4-nano", "answer_accuracy"]
    assert (line["n"], line["planned"], line["complete"]) == (1, 2, False)
    judged(raw, "toy", "dense", "Q2", scores={"answer_accuracy": 0.0}, limit=0,
           long_context_sample=40)
    lines = ragas(raw)
    assert [(lines["dense", "gpt-5.4-nano", m]["planned"],
             lines["dense", "gpt-5.4-nano", m]["complete"])
            for m in ("answer_accuracy", "faithfulness")] == [(2, True), (2, False)]


def test_a_judge_run_with_a_limit_is_measured_against_its_sample(raw):
    sample = answerable_ids(load_questions("vault-S"), 8)
    assert sample is not None
    write(raw, "vault-S", "dense", 0, [answered(i) for i in ("F001", "F002", *sorted(sample))])
    for i in sorted(sample)[:-1]:
        judged(raw, "vault-S", "dense", i, judge="gpt-5.4-mini",
               scores={"answer_accuracy": 1.0}, limit=8, long_context_sample=40)
    line = ragas(raw)["dense", "gpt-5.4-mini", "answer_accuracy"]
    assert (line["n"], line["planned"], line["complete"]) == (7, 8, False)


def test_long_context_faithfulness_is_meant_only_for_its_sample(raw):
    sample = answerable_ids(load_questions("vault-S"), 4)
    assert sample is not None
    outside = ["F001", "F002"]
    write(raw, "vault-S", "long_context", 0,
          [answered(i, arm="long_context") for i in (*sorted(sample), *outside)])
    for i in (*sorted(sample), *outside):
        scores = {"answer_accuracy": 1.0} | ({"faithfulness": 0.5} if i in sample else {})
        judged(raw, "vault-S", "long_context", i, scores=scores, limit=0, long_context_sample=4)
    lines = ragas(raw)
    assert [(lines["long_context", "gpt-5.4-nano", m]["planned"],
             lines["long_context", "gpt-5.4-nano", m]["complete"])
            for m in ("answer_accuracy", "faithfulness")] == [(6, True), (4, True)]


def test_a_metric_that_only_failed_is_left_for_a_rerun_and_not_complete(raw):
    write(raw, "toy", "dense", 0, [answered(i, "toy") for i in ("Q1", "Q2", "Q3")])
    judged(raw, "toy", "dense", "Q1", scores={"answer_accuracy": 1.0}, limit=0)
    failure = {"scores": {"answer_accuracy": None}, "errors": {"answer_accuracy": "E"},
               "limit": 0}
    judged(raw, "toy", "dense", "Q2", **failure)
    line = ragas(raw)["dense", "gpt-5.4-nano", "answer_accuracy"]
    assert (line["n"], line["planned"], line["not_scored"], line["complete"]) == (1, 2, 1, False)
    # given up after three failures, a rerun grades it no more: nothing is left to do
    judged(raw, "toy", "dense", "Q2", **failure)
    judged(raw, "toy", "dense", "Q2", **failure)
    line = ragas(raw)["dense", "gpt-5.4-nano", "answer_accuracy"]
    assert (line["n"], line["planned"], line["gave_up"], line["complete"]) == (1, 2, 1, True)


def test_a_metric_planned_but_never_graded_gets_a_line(raw):
    write(raw, "toy", "dense", 0, [answered(i, "toy") for i in ("Q1", "Q2", "Q3")])
    judged(raw, "toy", "dense", "Q1", scores={"answer_accuracy": 1.0}, limit=0)
    line = ragas(raw)["dense", "gpt-5.4-nano", "context_recall"]
    assert (line["n"], line["answers"], line["planned"], line["complete"]) == (0, 1, 2, False)

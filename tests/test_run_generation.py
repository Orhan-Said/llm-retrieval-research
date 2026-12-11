import argparse
import asyncio
import json
from collections import Counter
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage
from toy import FakeAsk

from lrr import run_generation as rg
from lrr.arms import agentic, kg, simple, vault_mcp
from lrr.arms.base import Outcome
from lrr.budget import Budget, Estimate, open_budget, recorded_spend
from lrr.llm import Call, record
from lrr.store import ContextStore, read_rows

QUESTIONS = [
    {"id": "Q1", "type": "factoid", "subtype": "x", "question": "kiwi", "answer": ["Beta"],
     "answer_kind": "entity", "evidence": [["Beta"]]},
    {"id": "Q2", "type": "factoid", "subtype": "x", "question": "mango", "answer": ["Gamma"],
     "answer_kind": "entity", "evidence": [["Gamma"], ["Alpha"]]},
    {"id": "Q3", "type": "unanswerable", "subtype": "x", "question": "Alpha", "answer": [],
     "answer_kind": "none", "evidence": []},
]


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(rg, "OUT", tmp_path)
    return tmp_path


# Six answerable questions of one kind, for runs that need more than three.
SIX = [{**QUESTIONS[0], "id": f"S{n}"} for n in range(6)]


def paid(usd: float, stop: str = "end_turn") -> Call:
    return Call("answer", "fake", 100, 0, 0, 10, 0.5, usd, stop)


def test_a_row_scores_the_answer_the_retrieval_and_the_cost(out):
    outcome = Outcome("It is Gamma.\nANSWER: Gamma", ["[Gamma]\nmango", "[Beta]\nkiwi"],
                      ["Gamma", "Beta"], [paid(0.01), paid(0.02)], retrieval_s=0.123456)
    row = rg.to_row(QUESTIONS[1], "bm25", 2, "toy", outcome, 1.5, ContextStore(out / "c.jsonl"))
    assert (row["answer"], row["parsed"], row["em"], row["abstained"]) == ("Gamma", True, 1.0, 0.0)
    assert row["usd"] == pytest.approx(0.03)
    assert (row["llm_s"], row["retrieval_s"], row["total_s"]) == (1.0, 0.1235, 1.5)
    assert row["recall@5"] == 0.5        # Gamma found, Alpha not
    assert row["complete@5"] == 0.0
    assert row["mrr"] == 1.0
    assert len(row["context_ids"]) == 2
    assert row["context_tokens"] == 10  # o200k tokens of the two context blocks
    assert (row["arm"], row["repeat"], row["corpus"]) == ("bm25", 2, "toy")


def test_a_reply_without_an_answer_line_is_wrong_and_flagged(out):
    row = rg.to_row(QUESTIONS[0], "bm25", 0, "toy", Outcome("Probably Beta."), 0.1,
                    ContextStore(out / "c.jsonl"))
    assert (row["answer"], row["parsed"], row["em"]) == (None, False, 0.0)
    assert "recall@5" not in row  # nothing was retrieved, so there is nothing to score


def test_abstaining_on_an_unanswerable_question_is_correct(out):
    row = rg.to_row(QUESTIONS[2], "bm25", 0, "toy", Outcome("ANSWER: NOT_FOUND"), 0.1,
                    ContextStore(out / "c.jsonl"))
    assert (row["em"], row["abstained"]) == (1.0, 1.0)


def run(bench, arm, out, budget=None, name="fake", concurrency=1, questions=QUESTIONS,
        first=0.0):
    budget = budget or Budget(100.0)
    counts = asyncio.run(rg.run_arm(bench, name, arm, questions, 0, ContextStore(out / "c.jsonl"),
                                    budget, concurrency, Estimate(first)))
    return counts, budget


def test_a_rerun_skips_finished_questions_and_retries_failed_ones(bench, out):
    attempts = []

    async def flaky(_bench, q):
        attempts.append(q["id"])
        if q["id"] == "Q2" and attempts.count("Q2") == 1:
            raise TimeoutError("slow")
        return Outcome("ANSWER: Beta", calls=[paid(0.5)])

    first, budget = run(bench, flaky, out)
    assert first == {"ran": 2, "errors": 1, "skipped_budget": 0, "already": 0}
    assert budget.spent == 1.0
    rows = read_rows(out / "toy__fake__r0.jsonl")
    assert [r["id"] for r in rows] == ["Q1", "Q2", "Q3"]
    assert rows[1]["error"] == "TimeoutError: slow"
    second, _ = run(bench, flaky, out)
    assert second == {"ran": 1, "errors": 0, "skipped_budget": 0, "already": 2}
    assert attempts == ["Q1", "Q2", "Q3", "Q2"]


def test_the_spend_cap_stops_new_calls(bench, out):
    async def costly(_bench, _q):
        return Outcome("ANSWER: Beta", calls=[paid(0.6)])

    counts, budget = run(bench, costly, out, Budget(1.0), first=0.6)
    # $0.60 reserved a question: a second would make $1.20, so it is never started
    assert counts == {"ran": 1, "errors": 0, "skipped_budget": 2, "already": 0}
    assert budget.spent == pytest.approx(0.6)
    assert budget.reserved == 0.0


def test_the_cap_holds_with_several_questions_in_flight(bench, out):
    seen = []

    async def costly(_bench, _q):
        seen.append(budget.spent + budget.reserved)  # what is committed while this one runs
        await asyncio.sleep(0.01)
        return Outcome("ANSWER: Beta", calls=[paid(0.25)])

    budget = Budget(0.6)
    counts, _ = run(bench, costly, out, budget, concurrency=3, questions=SIX, first=0.25)
    # Two reservations of $0.25 fit under $0.60, a third never does: without them,
    # three questions would start at once and spend $0.75.
    assert counts == {"ran": 2, "errors": 0, "skipped_budget": 4, "already": 0}
    assert budget.spent == pytest.approx(0.5)
    assert max(seen) <= 0.6
    assert sum(r["usd"] for r in read_rows(out / "toy__fake__r0.jsonl")) == pytest.approx(0.5)


def test_a_question_that_costs_more_than_it_reserved_can_pass_the_cap(bench, out):
    """What the budget does not promise: an estimate that is too low lets the
    questions already in flight spend past the cap. Later questions reserve the
    largest real cost seen, so the excess stops there."""
    async def costly(_bench, _q):
        await asyncio.sleep(0.01)
        return Outcome("ANSWER: Beta", calls=[paid(0.25)])

    counts, budget = run(bench, costly, out, Budget(0.6), concurrency=3, first=0.1)
    assert counts == {"ran": 3, "errors": 0, "skipped_budget": 0, "already": 0}
    assert budget.spent == pytest.approx(0.75)  # 3 x $0.25 in flight on $0.10 reservations
    one_at_a_time, budget = run(bench, costly, out, Budget(0.6), name="serial", first=0.1)
    assert one_at_a_time == {"ran": 2, "errors": 0, "skipped_budget": 1, "already": 0}
    assert budget.spent == pytest.approx(0.5)  # the second reserved $0.25, the third did not fit


def test_a_question_that_fails_after_paying_is_charged_and_written(bench, out):
    async def fails_late(_bench, _q):
        # one paid model call (800,000 output tokens at $0.50/M = $0.40), then an error
        record(AIMessage(content="", response_metadata={"usage": {
            "input_tokens": 0, "output_tokens": 800_000}}), "agent", 0.2)
        raise ConnectionError("overloaded after retries")

    counts, budget = run(bench, fails_late, out, Budget(1.0), questions=QUESTIONS[:1])
    assert counts == {"ran": 0, "errors": 1, "skipped_budget": 0, "already": 0}
    assert budget.spent == pytest.approx(0.4)
    assert budget.reserved == 0.0
    row = read_rows(out / "toy__fake__r0.jsonl")[0]
    assert row["error"] == "ConnectionError: overloaded after retries"
    assert row["usd"] == pytest.approx(0.4)
    assert [c["purpose"] for c in row["calls"]] == ["agent"]
    # the summary counts a question that never got a good row as wrong, by its type
    assert (row["type"], row["subtype"], row["answer_kind"]) == ("factoid", "x", "entity")


def test_a_second_invocation_starts_from_the_spend_already_recorded(bench, out, capsys):
    async def costly(_bench, _q):
        return Outcome("ANSWER: Beta", calls=[paid(0.25)])

    paths = rg.output_paths("toy", ["fake"], 1)
    assert paths == [out / "toy__fake__r0.jsonl"]
    run(bench, costly, out, open_budget(1.0, paths), questions=SIX[:2], first=0.25)
    capsys.readouterr()
    budget = open_budget(1.0, paths)
    assert capsys.readouterr().out == "already spent $0.5000 of $1.00\n"
    counts, _ = run(bench, costly, out, budget, questions=SIX, first=0.25)
    # $0.50 left of the $1 cap: two more questions, not four
    assert counts == {"ran": 2, "errors": 0, "skipped_budget": 2, "already": 2}
    assert budget.spent == pytest.approx(1.0)


def test_a_cancelled_run_leaves_the_spend_it_paid_for_the_next_run(bench, out):
    """Ctrl-C cancels every question in flight. One that already paid for a call
    must leave that spend in the file, or a rerun with the same cap spends it again;
    one that paid nothing leaves no row."""
    path = out / "toy__fake__r0.jsonl"

    async def hangs(_bench, q) -> Outcome:
        if q["id"] == "Q1":  # $0.40: 800,000 output tokens at $0.50/M
            record(AIMessage(content="", response_metadata={"usage": {
                "input_tokens": 0, "output_tokens": 800_000}}), "agent", 0.2)
        started.add(q["id"])
        await asyncio.sleep(3600)
        return Outcome("never reached: the test cancels first")

    async def interrupted():
        budget = Budget(1.0)
        task = asyncio.create_task(rg.run_arm(bench, "fake", hangs, QUESTIONS[:2], 0,
                                              ContextStore(out / "c.jsonl"), budget, 2,
                                              Estimate(0.0)))
        while len(started) < 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return budget

    started: set[str] = set()
    budget = asyncio.run(interrupted())
    assert (budget.spent, budget.reserved) == (pytest.approx(0.4), 0.0)
    rows = read_rows(path)
    assert [(r["id"], r["error"], r["interrupted"]) for r in rows] == [
        ("Q1", "CancelledError", True)]
    assert [c["purpose"] for c in rows[0]["calls"]] == ["agent"]
    assert recorded_spend([path]) == pytest.approx(0.4)

    async def answers(_bench, _q):
        return Outcome("ANSWER: Beta", calls=[paid(0.25)])

    # the next invocation sees the $0.40 and retries both questions
    counts, budget = run(bench, answers, out, open_budget(1.0, [path]), questions=QUESTIONS[:2])
    assert counts == {"ran": 2, "errors": 0, "skipped_budget": 0, "already": 0}
    assert budget.spent == pytest.approx(0.9)


def test_recorded_spend_includes_failed_rows(bench, out):
    path = out / "toy__fake__r0.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [
        {"id": "Q1", "usd": 0.25}, {"id": "Q2", "error": "ConnectionError: x", "usd": 0.5}]))
    assert open_budget(1.0, [path]).spent == pytest.approx(0.75)


def test_a_reply_cut_off_at_max_tokens_is_marked_truncated(out):
    outcome = Outcome("Let me think", calls=[paid(0.01), paid(0.01, "max_tokens")])
    row = rg.to_row(QUESTIONS[0], "hyde", 0, "toy", outcome, 0.1, ContextStore(out / "c.jsonl"))
    assert (row["truncated"], row["stop_reason"], row["parsed"]) == (True, "max_tokens", False)
    assert [c["stop_reason"] for c in row["calls"]] == ["end_turn", "max_tokens"]
    whole = rg.to_row(QUESTIONS[0], "hyde", 0, "toy", Outcome("ANSWER: Beta", calls=[paid(0.01)]),
                      0.1, ContextStore(out / "c.jsonl"))
    assert (whole["truncated"], whole["stop_reason"]) == (False, "end_turn")


def test_limit_takes_a_fixed_sample_over_every_question_type():
    picked = rg.pick_questions("vault-S", limit=10, ids=None)
    assert Counter(q["type"] for q in picked) == {
        "cross-note": 2, "factoid": 2, "link-following": 2, "multi-hop": 2, "unanswerable": 2}
    assert [q["id"] for q in picked] == [q["id"] for q in rg.pick_questions("vault-S", 10, None)]


def test_ids_pick_exactly_those_questions():
    first = rg.pick_questions("vault-S", limit=0, ids=None)[0]["id"]
    assert [q["id"] for q in rg.pick_questions("vault-S", limit=10, ids=[first])] == [first]


def test_long_context_sends_one_question_alone_before_the_rest(bench, out):
    running, order = [0], []

    async def watched(_bench, q):
        running[0] += 1
        order.append((q["id"], running[0]))
        await asyncio.sleep(0.01)
        running[0] -= 1
        return Outcome("ANSWER: Beta", calls=[paid(0.0)])

    run(bench, watched, out, name="long_context", concurrency=3)
    assert order[0] == ("Q1", 1)      # alone, so it writes the cache
    assert order[1:] == [("Q2", 1), ("Q3", 2)]  # then the rest together, reading it


def test_arms_that_need_a_vault_refuse_a_corpus_without_one(bench):
    bench.index.vault = None

    async def open_it():
        async with rg.open_arm("graph_expand", bench):
            pass

    with pytest.raises(ValueError, match="needs a vault"):
        asyncio.run(open_it())


def test_every_listed_arm_that_needs_no_server_or_graph_can_be_opened(bench, monkeypatch):
    monkeypatch.setattr(rg, "build_index", lambda *_a, **_k: bench.index)
    monkeypatch.setattr(simple, "ask", FakeAsk("ANSWER: Beta"))

    async def answer(name):
        async with rg.open_arm(name, bench) as arm:
            return (await arm(bench, {"question": "kiwi"})).reply

    for name in ("closed_book", "long_context", "bm25", "dense", "hybrid", "hybrid_rerank",
                 "parent_doc", "graph_expand", "graph_ppr"):
        assert asyncio.run(answer(name)) == "ANSWER: Beta", name
    with pytest.raises(ValueError, match="unknown arm"):
        asyncio.run(answer("nonsense"))


def test_notes_an_agent_showed_are_not_scored_as_a_ranking(out):
    # Q2 needs Gamma and Alpha; the agent showed Beta, then Gamma, then Delta
    outcome = Outcome("ANSWER: Gamma", ["a", "b", "c"], ["Beta", "Gamma", "Delta"],
                      [paid(0.01)], trace={"tool_calls": 4}, ranked=False)
    row = rg.to_row(QUESTIONS[1], "agentic_vault", 0, "toy", outcome, 1.0,
                    ContextStore(out / "c.jsonl"))
    assert (row["ranked"], row["evidence_shown"], row["notes_shown"], row["tool_calls"]) == (
        False, 0.5, 3, 4)
    for metric in ("mrr", "recall@5", "recall@10", "complete@5", "ndcg@10"):
        assert metric not in row


def test_an_agent_that_showed_no_notes_found_no_evidence(out):
    outcome = Outcome("ANSWER: NOT_FOUND", trace={"tool_calls": 1}, ranked=False)
    row = rg.to_row(QUESTIONS[0], "agentic_search", 0, "toy", outcome, 1.0,
                    ContextStore(out / "c.jsonl"))
    assert (row["evidence_shown"], row["notes_shown"], row["tool_calls"]) == (0.0, 0, 1)
    unanswerable = rg.to_row(QUESTIONS[2], "agentic_search", 0, "toy", outcome, 1.0,
                             ContextStore(out / "c.jsonl"))
    assert "evidence_shown" not in unanswerable  # no evidence to find
    assert unanswerable["notes_shown"] == 0


def test_a_ranked_row_says_it_is_ranked(out):
    row = rg.to_row(QUESTIONS[0], "bm25", 0, "toy", Outcome("ANSWER: Beta", docs=["Beta"]), 0.1,
                    ContextStore(out / "c.jsonl"))
    assert (row["ranked"], row["recall@5"]) == (True, 1.0)
    assert "evidence_shown" not in row


def test_the_partial_graph_flag_reaches_the_knowledge_graph_arm(bench, monkeypatch):
    seen = []
    monkeypatch.setattr(kg, "make_kg_rag", lambda index, allow_partial=False: seen.append(
        allow_partial) or "arm")

    async def open_it(**flags):
        async with rg.open_arm("kg_rag", bench, **flags) as arm:
            return arm

    assert asyncio.run(open_it()) == "arm"
    asyncio.run(open_it(partial_graph=True))
    assert seen == [False, True]


def test_the_vault_server_is_started_for_this_vault_with_the_arms_tools(bench, monkeypatch):
    started = []

    @asynccontextmanager
    async def server(vault, notes, tools=""):
        started.append((vault, notes, tools))
        yield []

    monkeypatch.setattr(vault_mcp, "vault_server", server)
    monkeypatch.setattr(agentic, "make_agent", lambda tools: "agent")

    async def open_it(name):
        async with rg.open_arm(name, bench) as arm:
            return arm

    assert asyncio.run(open_it("agentic_search")) == "agent"
    asyncio.run(open_it("agentic_vault"))
    root = str(bench.index.vault.root)
    assert started == [(root, 4, "search_notes,read_note"), (root, 4, "")]


def test_a_stop_at_the_spend_cap_leaves_a_balanced_slice_of_the_question_types(bench, out):
    async def costly(_bench, _q):
        return Outcome("ANSWER: Beta", calls=[paid(0.1)])

    questions = rg.pick_questions("vault-S", limit=0, ids=None)
    counts, _ = run(bench, costly, out, Budget(1.0), questions=questions, first=0.1)
    assert (counts["ran"], counts["skipped_budget"]) == (10, 170)
    rows = read_rows(out / "toy__fake__r0.jsonl")
    assert Counter(r["type"] for r in rows) == {
        "cross-note": 2, "factoid": 2, "link-following": 2, "multi-hop": 2, "unanswerable": 2}


def test_questions_are_started_in_turns_over_the_types_not_in_file_order():
    everything = rg.pick_questions("vault-S", limit=0, ids=None)
    assert [q["type"] for q in everything[:5]] == [
        "cross-note", "factoid", "link-following", "multi-hop", "unanswerable"]
    sample = rg.pick_questions("vault-S", limit=10, ids=None)
    assert [q["id"] for q in sample] == [q["id"] for q in everything[:10]]
    some = [everything[7]["id"], everything[2]["id"]]
    assert [q["id"] for q in rg.pick_questions("vault-S", 0, some)] == some[::-1]


def test_every_row_records_the_plan_and_the_code_it_came_from(bench, out):
    async def flaky(_bench, q):
        if q["id"] == "Q2":
            raise TimeoutError("slow")
        return Outcome("ANSWER: Beta", calls=[paid(0.01)])

    stamp = {"limit": 10, "commit": "abc1234", "code": "0123456789"}
    asyncio.run(rg.run_arm(bench, "fake", flaky, QUESTIONS, 0, ContextStore(out / "c.jsonl"),
                           Budget(1.0), 1, Estimate(0.0), stamp))
    rows = read_rows(out / "toy__fake__r0.jsonl")
    assert [(r["id"], r["limit"], r["commit"], r["code"]) for r in rows] == [
        ("Q1", 10, "abc1234", "0123456789"), ("Q2", 10, "abc1234", "0123456789"),
        ("Q3", 10, "abc1234", "0123456789")]
    assert rows[1]["error"] == "TimeoutError: slow"


def test_the_stamp_names_the_limit_or_the_ids_and_the_code_version(monkeypatch):
    monkeypatch.setattr(rg, "versions", lambda: {"commit": "abc1234", "code": "0123456789"})
    assert rg.run_stamp(argparse.Namespace(limit=10, ids=None)) == {
        "limit": 10, "commit": "abc1234", "code": "0123456789"}
    assert rg.run_stamp(argparse.Namespace(limit=0, ids=["Q2", "Q1"])) == {
        "limit": 0, "ids": ["Q1", "Q2"], "commit": "abc1234", "code": "0123456789"}


@pytest.fixture
def offline(bench, out, monkeypatch):
    """main() on the toy bench: no index build, no model, no git."""
    monkeypatch.setattr(rg, "build_index", lambda *_a, **_k: bench.index)
    monkeypatch.setattr(rg, "load_questions", lambda _corpus: QUESTIONS)
    monkeypatch.setattr(rg, "versions", lambda: {"commit": "abc1234", "code": "0123456789"})
    monkeypatch.setattr(simple, "ask", FakeAsk("ANSWER: Beta"))
    return out


def test_a_run_stopped_at_the_cap_says_what_was_skipped_and_exits_3(offline, monkeypatch,
                                                                    capsys):
    monkeypatch.setattr("sys.argv", ["run_generation", "--corpus", "toy", "--repeats", "2",
                                     "--arms", "closed_book", "bm25", "--max-usd", "0"])
    with pytest.raises(SystemExit) as stop:
        rg.main()
    assert stop.value.code == 3
    last = capsys.readouterr().out.strip().splitlines()[-1]
    # three questions, two repeats, two arms: the count is answers, not distinct questions
    assert last == ("Stopped at the spend cap of $0.00: 12 answers not started (one per "
                    "question and repeat). Skipped: closed_book 6, bm25 6. Run the same "
                    "command again with a higher --max-usd to resume; questions already "
                    "answered are not paid for again.")


def test_a_run_that_finished_exits_normally_with_stamped_rows(offline, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run_generation", "--corpus", "toy", "--repeats", "1",
                                     "--limit", "2", "--arms", "closed_book", "--max-usd", "1"])
    rg.main()
    rows = read_rows(offline / "toy__closed_book__r0.jsonl")
    assert sorted((r["id"], r["limit"], r["code"]) for r in rows) == [
        ("Q2", 2, "0123456789"), ("Q3", 2, "0123456789")]  # the seeded balanced order

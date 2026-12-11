import argparse
import asyncio
import json
from collections import Counter

import pytest

from lrr import judge, judge_client
from lrr.arms.simple import WHOLE_CORPUS
from lrr.budget import Budget, recorded_spend
from lrr.corpus import load_questions
from lrr.judge_rows import JudgeInputs
from lrr.store import ContextStore, append_row, read_rows


def test_usage_reads_chat_completions_and_responses_shaped_bodies():
    usage = judge.Usage()
    usage.add({"usage": {"prompt_tokens": 1000, "completion_tokens": 200,
                         "prompt_tokens_details": {"cached_tokens": 400}}})
    usage.add({"usage": {"input_tokens": 500, "output_tokens": 50,
                         "input_tokens_details": {"cached_tokens": 0}}})
    assert vars(usage) == {"calls": 2, "fresh_input": 1100, "cached_input": 400, "output": 250}
    # gpt-5.4-nano: $0.20 in, $0.02 cached in, $1.25 out, per million tokens
    assert usage.usd("gpt-5.4-nano") == pytest.approx((1100 * 0.20 + 400 * 0.02 + 250 * 1.25) / 1e6)


def row(arm="bm25", kind="entity", contexts=("c1",)):
    return {"arm": arm, "answer_kind": kind, "context_ids": list(contexts)}


def test_metrics_are_chosen_by_what_the_row_can_support():
    everything = ("answer_relevancy", "answer_accuracy", "faithfulness", "context_precision",
                  "context_recall")
    assert judge.wanted_metrics(row(), sampled=False) == everything
    assert judge.wanted_metrics(row(kind="none"), sampled=True) == ()
    assert judge.wanted_metrics(row("closed_book", contexts=()), sampled=True) == (
        "answer_relevancy", "answer_accuracy")
    assert judge.wanted_metrics(row("long_context"), sampled=False) == (
        "answer_relevancy", "answer_accuracy")
    assert judge.wanted_metrics(row("long_context"), sampled=True) == (
        "answer_relevancy", "answer_accuracy", "faithfulness")


def test_the_long_context_sample_is_seeded_balanced_and_answerable():
    sample = judge.faithfulness_sample("vault-S", 40)
    assert sample == judge.faithfulness_sample("vault-S", 40)
    kinds = {q["id"]: q for q in load_questions("vault-S")}
    assert len(sample) == 40
    assert Counter(kinds[i]["type"] for i in sample) == {
        "cross-note": 10, "factoid": 10, "link-following": 10, "multi-hop": 10}
    assert all(kinds[i]["answer_kind"] != "none" for i in sample)


def test_the_agreement_sample_spans_every_answerable_type_not_the_first_rows():
    kinds = {q["id"]: q for q in load_questions("vault-S")}
    sample = judge.answerable_sample("vault-S", 8)
    larger = judge.answerable_sample("vault-S", 40)
    assert sample is not None and larger is not None
    # one 2-hop and one 3-hop question, one alias and one backlink (lrr.sampling.family)
    assert sample == {"F015", "F030", "M2-024", "M3-006", "X027", "X031", "L010", "L035"}
    assert Counter(kinds[i]["type"] for i in sample) == {
        "cross-note": 2, "factoid": 2, "link-following": 2, "multi-hop": 2}
    assert sample < larger  # a larger sample contains it
    assert judge.answerable_sample("vault-S", 0) is None  # no limit: every row


class Result:
    def __init__(self, value):
        self.value = value


class FakeMetric:
    def __init__(self, value, tokens):
        self.value, self.tokens, self.seen, self.calls = value, tokens, None, 0

    async def ascore(self, **arguments):
        self.seen = arguments
        self.calls += 1
        await asyncio.sleep(0)  # let the other metrics run in between
        meter = judge_client.METER.get()
        assert meter is not None
        meter.add({"usage": {"prompt_tokens": self.tokens, "completion_tokens": 0}})
        if isinstance(self.value, Exception):
            raise self.value
        return Result(self.value)


def fake_grader():
    grader = object.__new__(judge.Grader)  # skip loading the judge client and embeddings
    grader.model = "gpt-5.4-nano"
    grader.metrics = {"faithfulness": FakeMetric(0.5, 1_000_000),
                      "answer_relevancy": FakeMetric(float("nan"), 2_000_000),
                      "context_recall": FakeMetric(RuntimeError("judge said no"), 3_000_000),
                      "context_precision": FakeMetric(1.0, 0),
                      "answer_accuracy": FakeMetric(0.75, 0)}
    return grader


def test_grading_keeps_scores_errors_and_tokens_apart_per_metric():
    grader = fake_grader()
    graded = asyncio.run(grader.grade(JudgeInputs("Q?", "reply", "reference", ["ctx"]), (
        "faithfulness", "answer_relevancy", "context_recall")))
    assert graded["scores"] == {"faithfulness": 0.5, "answer_relevancy": None,
                                "context_recall": None}
    assert graded["errors"] == {"context_recall": "RuntimeError: judge said no"}
    assert {name: u["fresh_input"] for name, u in graded["usage"].items()} == {
        "faithfulness": 1_000_000, "answer_relevancy": 2_000_000, "context_recall": 3_000_000}
    assert graded["usd"] == pytest.approx(6 * 0.20)
    assert grader.metrics["faithfulness"].seen == {
        "user_input": "Q?", "response": "reply", "retrieved_contexts": ["ctx"]}
    assert grader.metrics["context_recall"].seen == {
        "user_input": "Q?", "retrieved_contexts": ["ctx"], "reference": "reference"}


def test_answer_accuracy_grades_the_parsed_answer_and_the_row_says_so():
    grader = fake_grader()
    reply = "Kofi's note names the office.\nANSWER: Zaetroth Office"
    graded = asyncio.run(grader.grade(JudgeInputs("Q?", reply, "reference", ["ctx"]), (
        "answer_accuracy", "faithfulness", "answer_relevancy", "context_precision")))
    assert grader.metrics["answer_accuracy"].seen["response"] == "Zaetroth Office"
    assert grader.metrics["faithfulness"].seen["response"] == reply
    assert grader.metrics["answer_relevancy"].seen["response"] == reply
    assert graded["seen"] == {"answer_accuracy": "answer", "faithfulness": "reply",
                              "answer_relevancy": "reply"}
    assert graded["parsed"] is True


def test_the_meters_of_a_grade_are_visible_to_the_caller_while_it_runs():
    grader = fake_grader()
    meters: dict = {}
    asyncio.run(grader.grade(JudgeInputs("Q?", "reply", "reference", ["ctx"]),
                             ("faithfulness",), meters))
    assert meters["faithfulness"].fresh_input == 1_000_000


@pytest.fixture
def generated(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "GENERATED", tmp_path / "generation")
    monkeypatch.setattr(judge, "OUT", tmp_path / "judge")
    contexts = ContextStore(tmp_path / "generation" / "contexts__vault-S.jsonl")
    shown = contexts.put("[Kofi Delacroix]\nWorks out of the Zaetroth Office.")
    questions = {q["id"]: q for q in load_questions("vault-S")}
    unanswerable = next(q for q in questions.values() if q["answer_kind"] == "none")

    def write(arm, ids, context_ids, ranked=True):
        for i in ids:
            append_row(tmp_path / "generation" / f"vault-S__{arm}__r0.jsonl", {
                "arm": arm, "id": i, "type": questions[i]["type"],
                "answer_kind": questions[i]["answer_kind"], "reply": "ANSWER: Zaetroth Office",
                "context_ids": context_ids, "ranked": ranked})

    write("bm25", ["F001", "F002", unanswerable["id"]], [shown])
    append_row(tmp_path / "generation" / "vault-S__bm25__r0.jsonl", {"id": "F003", "error": "x"})
    write("long_context", ["F001", "F002"], [contexts.put(WHOLE_CORPUS)])
    write("agentic_vault", ["F001"], [shown, contexts.put("No note is titled X.")], ranked=False)
    return tmp_path


def judged_rows(folder, arm):
    return read_rows(folder / "judge" / f"vault-S__{arm}__r0__gpt-5.4-nano.jsonl")


def run(grader, arm="bm25", budget=None, ids=None, sample: set[str] | None = None):
    budget = budget or Budget(100.0)
    return asyncio.run(judge.judge_file(grader, "vault-S", arm, 0, ids, budget, 1, sample or set()))


def test_judging_a_file_skips_what_cannot_be_graded_and_resumes(generated):
    grader = fake_grader()
    counts = run(grader)
    assert counts == {"graded": 2, "with_errors": 2, "skipped_budget": 0, "already": 0,
                      "not_applicable": 1, "gave_up": 0}
    rows = judged_rows(generated, "bm25")
    assert sorted(r["id"] for r in rows) == ["F001", "F002"]
    assert rows[0]["scores"]["answer_accuracy"] == 0.75
    assert grader.metrics["faithfulness"].seen["retrieved_contexts"] == [
        "[Kofi Delacroix]\nWorks out of the Zaetroth Office."]
    assert grader.metrics["answer_accuracy"].seen["reference"] == (
        "Kofi Delacroix is on Team Guquodreil.")
    assert grader.metrics["answer_accuracy"].seen["response"] == "Zaetroth Office"
    assert rows[0]["seen"] == {"answer_relevancy": "reply", "answer_accuracy": "answer",
                               "faithfulness": "reply"}
    assert rows[0]["parsed"] is True
    # only the metric that failed is graded again, and the earlier scores are kept
    grader.metrics["context_recall"] = FakeMetric(1.0, 0)
    again = run(grader)
    assert (again["graded"], again["with_errors"], again["already"]) == (2, 0, 0)
    retried = judged_rows(generated, "bm25")[2:]
    assert [sorted(r["scores"]) for r in retried] == [["context_recall"], ["context_recall"]]
    assert grader.metrics["faithfulness"].calls == 2
    final = run(grader)
    assert (final["graded"], final["already"]) == (0, 2)


def test_a_metric_that_keeps_failing_is_given_up_after_three_attempts(generated):
    grader = fake_grader()
    for _ in range(3):
        assert run(grader)["graded"] == 2
    fourth = run(grader)
    assert (fourth["graded"], fourth["already"], fourth["gave_up"]) == (0, 2, 2)
    assert grader.metrics["context_recall"].calls == 6
    assert grader.metrics["faithfulness"].calls == 2


def test_the_agreement_sample_limits_which_rows_are_judged(generated):
    counts = run(fake_grader(), ids={"F002"})
    assert counts["graded"] == 1
    assert [r["id"] for r in judged_rows(generated, "bm25")] == ["F002"]


def test_an_agent_arm_gets_no_context_precision(generated):
    grader = fake_grader()
    run(grader, arm="agentic_vault")
    (graded,) = judged_rows(generated, "agentic_vault")
    assert sorted(graded["scores"]) == ["answer_accuracy", "answer_relevancy", "context_recall",
                                        "faithfulness"]
    assert grader.metrics["context_precision"].calls == 0


def test_the_long_context_arm_is_judged_against_the_real_corpus_text(generated):
    grader = fake_grader()
    run(grader, arm="long_context", sample={"F001"})
    shown = grader.metrics["faithfulness"].seen["retrieved_contexts"]
    assert len(shown) == 1
    assert shown[0].startswith('<note title="')
    assert "Works out of the [[Zaetroth Office]]" in shown[0]
    by_id = {r["id"]: r for r in judged_rows(generated, "long_context")}
    assert "faithfulness" in by_id["F001"]["scores"]      # in the sample
    assert "faithfulness" not in by_id["F002"]["scores"]  # not in the sample


def test_judging_stops_at_the_spend_cap_and_charges_failed_metrics(generated):
    budget = Budget(0.5)  # one row costs $1.20, a failed context_recall's $0.60 included
    counts = run(fake_grader(), budget=budget)
    assert (counts["graded"], counts["skipped_budget"]) == (1, 1)
    assert budget.spent == pytest.approx(1.20)
    assert budget.reserved == 0.0


class HangingMetric:
    """Pays for one call of 1M input tokens ($0.20), then waits to be cancelled."""

    def __init__(self, started: set[str], name: str):
        self.started, self.name = started, name

    async def ascore(self, **_arguments):
        meter = judge_client.METER.get()
        assert meter is not None
        meter.add({"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}})
        self.started.add(self.name)
        await asyncio.sleep(3600)


def test_a_cancelled_grade_leaves_the_spend_it_paid_for_the_next_run(generated):
    started: set[str] = set()
    grader = fake_grader()
    grader.metrics = {name: HangingMetric(started, name) for name in grader.metrics}

    async def interrupted():
        budget = Budget(100.0)
        task = asyncio.create_task(judge.judge_file(grader, "vault-S", "bm25", 0, {"F001"},
                                                    budget, 1, set()))
        while len(started) < 5:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return budget

    budget = asyncio.run(interrupted())
    assert (budget.spent, budget.reserved) == (pytest.approx(1.0), 0.0)
    (row,) = judged_rows(generated, "bm25")
    assert (row["id"], row["interrupted"], row["scores"], row["errors"]) == (
        "F001", "CancelledError", {}, {})
    assert {name: u["calls"] for name, u in row["usage"].items()} == {
        "answer_accuracy": 1, "answer_relevancy": 1, "context_precision": 1,
        "context_recall": 1, "faithfulness": 1}
    target = judge.target_path("vault-S", "bm25", 0, "gpt-5.4-nano")
    assert recorded_spend([target]) == pytest.approx(1.0)
    # an interruption uses up no attempt: the next run grades every metric of F001
    counts = run(fake_grader(), ids={"F001"})
    assert counts["graded"] == 1
    assert sorted(judged_rows(generated, "bm25")[1]["scores"]) == [
        "answer_accuracy", "answer_relevancy", "context_precision", "context_recall",
        "faithfulness"]


def namespace(**more):
    values = {"corpus": "vault-S", "arms": ["bm25"], "repeat": 0, "judge": "gpt-5.4-nano",
              "limit": 0, "long_context_sample": 40, "concurrency": 1, "max_usd": 1.2}
    return argparse.Namespace(**(values | more))


def test_a_second_invocation_starts_from_the_spend_already_recorded(generated, monkeypatch,
                                                                     capsys):
    grader = fake_grader()
    monkeypatch.setattr(judge, "Grader", lambda _model: grader)
    asyncio.run(judge.main_async(namespace()))
    first = capsys.readouterr().out
    assert first.startswith("already spent $0.0000 of $1.20\n")
    assert "'graded': 1" in first and "'skipped_budget': 1" in first
    assert len(judged_rows(generated, "bm25")) == 1
    # F001's failed context_recall would be retried, but the recorded $1.20 fills the cap
    asyncio.run(judge.main_async(namespace()))
    second = capsys.readouterr().out
    assert second.startswith("already spent $1.2000 of $1.20\n")
    assert "'graded': 0" in second and "'skipped_budget': 2" in second
    assert len(judged_rows(generated, "bm25")) == 1


def test_the_grader_refuses_a_judge_from_the_generators_vendor(monkeypatch):
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("the vendor check must run before anything is loaded")

    for name in ("metered_client", "llm_factory", "SerialEmbeddings"):
        monkeypatch.setattr(judge, name, must_not_run)
    with pytest.raises(ValueError, match="both anthropic models"):
        judge.Grader("claude-haiku-5-5")


def test_metering_ignores_bodies_without_usage():
    usage = judge.Usage()
    usage.add({"error": {"message": "nope"}})
    assert vars(usage) == {"calls": 1, "fresh_input": 0, "cached_input": 0, "output": 0}
    assert json.dumps(vars(usage))


def test_the_grader_built_through_its_constructor_talks_only_to_openai(tmp_path, monkeypatch):
    import sentence_transformers

    from lrr import keys

    class NoModel:
        def __init__(self, *_args, **_kwargs):
            pass

    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=test-from-file\n")
    monkeypatch.setattr(keys, "ENV_FILE", env)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", NoModel)
    grader = judge.Grader("gpt-5.4-nano")
    assert sorted(grader.metrics) == ["answer_accuracy", "answer_relevancy", "context_precision",
                                      "context_recall", "faithfulness"]
    client = grader.metrics["faithfulness"].llm.client
    assert str(client.base_url) == "https://api.openai.com/v1/"
    assert isinstance(grader.metrics["answer_relevancy"].embeddings,
                      judge_client.SerialEmbeddings)


def test_every_judged_row_records_the_sample_it_was_judged_under(generated, monkeypatch):
    grader = fake_grader()
    monkeypatch.setattr(judge, "Grader", lambda _model: grader)
    asyncio.run(judge.main_async(namespace(max_usd=100.0, long_context_sample=12)))
    rows = judged_rows(generated, "bm25")
    assert sorted((r["id"], r["limit"], r["long_context_sample"]) for r in rows) == [
        ("F001", 0, 12), ("F002", 0, 12)]


def test_a_judge_run_stopped_at_the_cap_says_what_was_skipped_and_exits_3(generated,
                                                                          monkeypatch, capsys):
    grader = fake_grader()
    monkeypatch.setattr(judge, "Grader", lambda _model: grader)
    monkeypatch.setattr("sys.argv", ["judge", "--arms", "bm25", "long_context",
                                     "--concurrency", "1", "--max-usd", "0.5"])
    with pytest.raises(SystemExit) as stop:
        judge.main()
    assert stop.value.code == 3
    last = capsys.readouterr().out.strip().splitlines()[-1]
    # bm25: F001 is graded for $1.20, which leaves no room for F002 or either long_context row
    assert last == ("Stopped at the spend cap of $0.50: 3 rows not started. Skipped: bm25 1, "
                    "long_context 2. Run the same command again with a higher --max-usd to "
                    "resume; metrics already graded are not paid for again.")


def test_a_judge_arm_the_cap_kept_from_writing_any_row_still_gets_its_lines(generated,
                                                                            monkeypatch):
    from lrr import summary_generation, summary_judge

    grader = fake_grader()
    monkeypatch.setattr(judge, "Grader", lambda _model: grader)
    for module in (summary_generation, summary_judge):
        monkeypatch.setattr(module, "RAW", generated)
    skipped = asyncio.run(judge.main_async(namespace(arms=["bm25", "long_context"],
                                                     max_usd=0.5)))
    assert skipped == {"bm25": 1, "long_context": 2}
    assert not judge.target_path("vault-S", "long_context", 0, "gpt-5.4-nano").exists()
    rows = summary_judge.ragas_table(summary_judge.load_judged(),
                                     summary_generation.load_generation().runs)
    lines = {(r["arm"], r["metric"]): r for r in rows}
    assert [(arm, lines[arm, "answer_accuracy"]["n"], lines[arm, "answer_accuracy"]["planned"],
             lines[arm, "answer_accuracy"]["complete"]) for arm in ("bm25", "long_context")] == [
        ("bm25", 1, 2, False), ("long_context", 0, 2, False)]

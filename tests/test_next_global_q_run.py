"""The paid answer runner on the toy bench: rows, resume, the stage budget, the cap,
long context alone first, refused and cancelled questions, and which summary set a
repeat reads. Every model call is a stand-in; none leaves the machine."""

import argparse
import asyncio

import pytest
from next_global_q_toy import (
    QUESTIONS,
    V1,
    RecordingAsk,
    write_partition,
    write_questions,
    write_summaries,
)

from lrr import keys
from lrr.arms import simple
from lrr.arms.base import Outcome
from lrr.budget import Budget, Estimate
from lrr.next import common
from lrr.next.global_q import arms, communities, paid, questions, run, summary
from lrr.store import ContextStore


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "toy")
    monkeypatch.setattr(paid, "require_keys", lambda *names: None)
    return tmp_path


def fake(monkeypatch, *replies) -> RecordingAsk:
    ask = RecordingAsk(*replies)
    monkeypatch.setattr(arms, "ask", ask)
    monkeypatch.setattr(simple, "ask", ask)
    return ask


def args(**over) -> argparse.Namespace:
    plain = {"corpus": "toy", "arms": ["gq_rag_ref"], "repeats": 1, "limit": 0, "ids": None,
             "concurrency": 2, "max_usd": 1.0}
    return argparse.Namespace(**(plain | over))


def rows_of(name: str) -> list[dict]:
    return common.read_rows("global_q", name)


def test_a_run_writes_one_scored_row_per_question_and_resumes(raw, bench, monkeypatch):
    write_questions()
    fake(monkeypatch, "Counted.\nANSWER: 1")
    skipped = asyncio.run(run.run_all(bench, args()))
    assert skipped == {}
    rows = rows_of("answers__toy__gq_rag_ref__r0")
    assert [r["id"] for r in rows] == ["GC01", "GC02", "GT01"]
    first = rows[0]
    assert first["code"] and first["commit"]
    assert first["questions_sha"] == questions.questions_sha(QUESTIONS)
    assert first["family"] == "incidents"
    assert (first["em"], first["primary"]) == (1.0, 1.0)
    assert rows[1]["primary"] == 0.0  # the truth is 2
    assert first["usd"] == pytest.approx(0.002)
    assert first["prompt_tokens"] == 100
    assert first["docs"]
    asyncio.run(run.run_all(bench, args()))
    assert len(rows_of("answers__toy__gq_rag_ref__r0")) == 3


def test_two_summary_targets_write_two_files(raw, bench, monkeypatch):
    write_questions()
    write_partition()
    for target in (300, 1200):
        write_summaries("toy", "C1", target, 0, [f"t{target} one", f"t{target} two",
                                                 f"t{target} three"])
    fake(monkeypatch, "score: 50 | one incident", "ANSWER: 1")
    asyncio.run(run.run_all(bench, args(arms=["gq_community_c1_t300",
                                              "gq_community_c1_t1200"], limit=1)))
    assert len(rows_of("answers__toy__gq_community_c1_t300__r0")) == 1
    assert len(rows_of("answers__toy__gq_community_c1_t1200__r0")) == 1
    row = rows_of("answers__toy__gq_community_c1_t1200__r0")[0]
    assert row["trace"]["target"] == 1200
    assert row["set"] == 0


def test_the_stage_budget_counts_every_paid_file_of_the_corpus(raw):
    common.write_rows("global_q", "summaries__toy__C1__t600__s0", [{"usd": 0.10, **V1}])
    common.write_rows("global_q", "answers__toy__gq_rag_ref__r0", [{"usd": 0.20, **V1}])
    common.write_rows("global_q", "answers__other__gq_rag_ref__r0", [{"usd": 5.0, **V1}])
    common.write_rows("global_q", "questions__toy", [{"id": "GC01", **V1}])
    assert paid.stage_budget("toy", 1.0).spent == pytest.approx(0.30)


def test_a_cap_below_one_reservation_stops_with_status_3(raw, bench, monkeypatch, capsys):
    write_questions()
    fake(monkeypatch, "ANSWER: 1")
    monkeypatch.setattr(run, "build_bench", lambda corpus: bench)
    monkeypatch.setattr("sys.argv", ["run", "--corpus", "toy", "--arms", "gq_rag_ref",
                                     "--repeats", "1", "--max-usd", "0.0001"])
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert stop.value.code == 3
    assert "Stopped at the spend cap of $0.0001: 3 answers not started" in capsys.readouterr(
        ).out
    assert rows_of("answers__toy__gq_rag_ref__r0") == []


def test_a_paid_command_without_a_key_fails_with_the_keys_message(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(keys, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["run", "--corpus", "vault-S", "--max-usd", "1"])
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        run.main()
    assert not (tmp_path / "raw").exists()


class OrderedAsk(RecordingAsk):
    """Logs when each call starts and ends, with a pause between, so that calls that
    overlap show up as interleaved."""

    def __init__(self, *replies) -> None:
        super().__init__(*replies)
        self.log: list[str] = []

    async def __call__(self, messages, purpose, model="fake"):
        question = dict(messages)["human"][-1]["text"]
        self.log.append(f"start {question}")
        await asyncio.sleep(0.01)
        self.log.append(f"end {question}")
        return await super().__call__(messages, purpose, model)


def test_long_context_runs_its_first_question_alone(raw, bench, monkeypatch):
    write_questions()
    ask = OrderedAsk("ANSWER: 1")
    monkeypatch.setattr(simple, "ask", ask)
    asyncio.run(run.run_all(bench, args(arms=["long_context"], concurrency=3)))
    first = f"Question: {QUESTIONS[0]['question']}"
    assert ask.log[:2] == [f"start {first}", f"end {first}"]
    assert len(ask.log) == 6
    assert ask.log[2].startswith("start") and ask.log[3].startswith("start")


class RateLimitError(Exception):
    """Named like the provider's error, whose name the runner matches."""


def failing_arm(error: BaseException):
    async def arm(_bench, q):
        await arms.ask([("human", q["question"])], "map")
        raise error

    return arm


def run_one(bench, arm, name: str, budget: Budget | None = None) -> dict:
    qs = [q | V1 for q in QUESTIONS[:1]]
    contexts = ContextStore(common.raw_path("global_q", "contexts__toy"))
    return asyncio.run(run.run_arm(bench, name, arm, qs, 0, contexts, budget or Budget(1.0),
                                   1, Estimate(0.01), {"set": None, **V1}))


def test_a_refused_question_is_kept_apart_from_wrong_answers(raw, bench, monkeypatch):
    write_questions()
    fake(monkeypatch, "score: 1 | x")
    counts = run_one(bench, failing_arm(RateLimitError("rate limited, retry later")),
                     "gq_source_mr")
    assert counts["rejected"] == 1
    row = rows_of("answers__toy__gq_source_mr__r0")[0]
    assert row["rejected"] is True
    assert row["error"].startswith("RateLimitError")
    assert len(row["calls"]) == 1
    assert row["usd"] == pytest.approx(0.002)
    good = [{"arm": "gq_community_c1_t600", "repeat": 0, "id": "GC01", "family": "incidents",
             "scope": "corpus", "kind": "number", "primary": 1.0, "usd": 0.002, **V1}]
    table = summary.answers_table("toy", good + [row], [q | V1 for q in QUESTIONS[:1]], 1)
    source = next(r for r in table if r["arm"] == "gq_source_mr" and r["scope"] == "corpus")
    assert (source["rejected"], source["errors"], source["n"]) == (1, 0, 0)
    assert source["complete"] is False
    contrast = summary.contrast_row("toy", "gq_source_mr", "gq_community_c1_t600", "H3",
                                    good + [row], [q | V1 for q in QUESTIONS[:1]], 1)
    assert contrast["complete"] is False
    assert contrast["missing"] == "gq_source_mr r0 GC01"
    assert "diff" not in contrast


def test_a_cancelled_question_with_paid_calls_leaves_an_interrupted_row(raw, bench,
                                                                         monkeypatch):
    write_questions()
    fake(monkeypatch, "score: 1 | x")
    budget = Budget(1.0)
    with pytest.raises(asyncio.CancelledError):
        run_one(bench, failing_arm(asyncio.CancelledError()), "gq_bm25_mr", budget)
    row = rows_of("answers__toy__gq_bm25_mr__r0")[0]
    assert row["interrupted"] is True
    assert row["usd"] == pytest.approx(0.002)
    assert budget.spent == pytest.approx(0.002)


def test_repeat_one_of_the_small_vault_reads_summary_set_one(raw, bench, monkeypatch):
    write_partition("vault-S")
    write_summaries("vault-S", "C1", 600, 0, ["set zero a", "set zero b", "set zero c"])
    write_summaries("vault-S", "C1", 600, 1, ["set one a", "set one b", "set one c"])
    assert run.summary_set("vault-S", "gq_community_c1_t600", 1) == 1
    assert run.summary_set("vault-S", "gq_community_c1_t300", 0) == 0
    assert run.summary_set("vault-L", "gq_community_c1_t600", 0) == 0
    with pytest.raises(ValueError, match="summary set"):
        run.summary_set("vault-L", "gq_community_c1_t600", 1)
    ask = fake(monkeypatch, "score: 10 | y", "ANSWER: 1")
    arm, set_no = run.open_arm("gq_community_c1_t600", "vault-S", 1)
    outcome = asyncio.run(arm(bench, {"id": "GC01", "question": "How many?"}))
    assert isinstance(outcome, Outcome)
    assert set_no == 1
    assert "set one" in ask.human(0)
    assert "set zero" not in ask.human(0)


def test_the_runner_leaves_the_arguments_it_was_given_unchanged(raw, monkeypatch):
    seen: list[argparse.Namespace] = []

    async def run_all(_bench, given):
        seen.append(given)
        return {}

    monkeypatch.setattr(run, "build_bench", lambda corpus: None)
    monkeypatch.setattr(run, "run_all", run_all)
    monkeypatch.setattr(run.preflight, "concurrency_for", lambda corpus: 5)
    given = args(concurrency=None, repeats=None)
    asyncio.run(run.main_async(given))
    assert (given.concurrency, given.repeats) == (None, None)
    assert (seen[0].concurrency, seen[0].repeats) == (5, 1)
    assert seen[0] is not given

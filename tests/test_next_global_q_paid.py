"""The other paid steps with stand-ins for every model: summary building and resume,
the re-reduce, the judge (and its refusal of a judge from the generator's family), the
preflight concurrency rule, and a summary with no answer rows."""

import asyncio

import pytest
from next_global_q_toy import (
    C1,
    PARTITION,
    QUESTIONS,
    V1,
    RecordingAsk,
    write_partition,
    write_questions,
)

from lrr import keys
from lrr.budget import Budget
from lrr.judge_client import Usage
from lrr.next import common
from lrr.next.global_q import arms, communities, judge, preflight, rereduce, summaries, summary


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "toy")
    return tmp_path


DOCS = {"Alpha": "alpha text", "Beta": "beta text", "Gamma": "gamma text",
        "Delta": "delta text"}


def test_a_summary_set_is_built_once_and_resumed(raw, monkeypatch):
    write_partition()
    ask = RecordingAsk("A summary.")
    monkeypatch.setattr(summaries, "ask", ask)
    counts = asyncio.run(summaries.build_set("toy", DOCS, "C1", 600, 0, Budget(1.0), 2, V1,
                                             limit=2))
    assert (counts["ran"], counts["already"]) == (2, 0)
    assert '<note title="Alpha">' in ask.human(0) or '<note title="Delta">' in ask.human(0)
    counts = asyncio.run(summaries.build_set("toy", DOCS, "C1", 600, 0, Budget(1.0), 2, V1))
    assert (counts["ran"], counts["already"]) == (1, 2)
    rows = summaries.load_set("toy", "C1", 600, 0)
    assert [r["community"] for r in rows] == [0, 1, 2]
    assert [r["members"] for r in rows] == C1
    assert {r["partition_sha"] for r in rows} == {PARTITION}
    assert sum(r["usd"] for r in rows) == pytest.approx(0.006)


def test_a_failed_summary_keeps_its_spend_and_is_retried(raw, monkeypatch):
    write_partition()
    monkeypatch.setattr(summaries, "ask", RecordingAsk(RuntimeError("prompt is too long")))
    budget = Budget(1.0)
    counts = asyncio.run(summaries.build_set("toy", DOCS, "C0", 600, 0, budget, 1, V1))
    assert (counts["errors"], counts["ran"]) == (2, 0)
    rows = common.read_rows("global_q", "summaries__toy__C0__t600__s0")
    assert all(r["rejected"] for r in rows)
    with pytest.raises(ValueError, match="community 0"):
        summaries.load_set("toy", "C0", 600, 0)


def answer(qid: str, point_tokens: int, arm: str = "gq_source_mr") -> dict:
    points = [[80, 0, 0, "one incident mentions mango"], [10, 1, 0, "nothing much"]]
    return {"corpus": "toy", "arm": arm, "repeat": 0, "id": qid, "reply": "ANSWER: 1",
            "trace": {"point_tokens": point_tokens, "point_tokens_dropped": 0,
                      "points": points}, "usd": 0.01, "set": None, **V1}


def test_the_rereduce_redoes_large_rows_and_copies_small_ones(raw, monkeypatch):
    write_questions()
    common.write_rows("global_q", "answers__toy__gq_source_mr__r0",
                      [answer("GC01", 9000), answer("GC02", 300)])
    ask = RecordingAsk("ANSWER: 1")
    monkeypatch.setattr(arms, "ask", ask)
    by_id = {q["id"]: q | V1 for q in QUESTIONS}
    counts = asyncio.run(rereduce.rereduce_file("toy", "gq_source_mr", 0, by_id, Budget(1.0),
                                                2, V1, 0))
    assert (counts["ran"], counts["copied"]) == (1, 1)
    assert len(ask.seen) == 1
    assert "one incident mentions mango" in ask.human(0)
    rows = {r["id"]: r for r in common.read_rows("global_q",
                                                 "answers__toy__gq_source_mr_rc8k__r0")}
    assert rows["GC01"]["primary"] == 1.0
    assert rows["GC01"]["trace"]["reduce_cap"] == 8000
    assert rows["GC01"]["usd"] == pytest.approx(0.002)
    assert (rows["GC02"]["copied"], rows["GC02"]["usd"]) == (True, 0.0)
    assert rereduce.sources("toy") == [("gq_source_mr", 0)]


def test_a_judge_from_the_generators_family_is_refused(raw):
    with pytest.raises(ValueError, match="both anthropic models"):
        asyncio.run(judge.judge_rows("toy", ["gq_rag_ref"], Budget(1.0),
                                     model="claude-haiku-5-5",
                                     grader_for=lambda model: pytest.fail("built a grader")))


def test_the_judge_cap_matches_the_studys():
    from lrr.judge import MAX_TOKENS

    assert judge.JUDGE_MAX_TOKENS == MAX_TOKENS


class FakeGrader:
    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []

    async def grade(self, inputs, wanted, meters):
        self.seen.append((inputs.reply, inputs.reference))
        meters["answer_accuracy"] = Usage(calls=1, fresh_input=1000, output=100)
        return {"scores": {"answer_accuracy": 0.75}, "errors": {}, "usage": {},
                "usd": 0.0001, "seen": {}, "parsed": True}


def test_the_judge_grades_only_theme_rows_of_repeat_0(raw):
    write_questions()
    rows = [{"corpus": "toy", "arm": "gq_rag_ref", "repeat": 0, "id": q["id"],
             "reply": f"ANSWER: {q['id']}", "answer": q["id"], "primary": 0.5, **V1}
            for q in QUESTIONS]
    common.write_rows("global_q", "answers__toy__gq_rag_ref__r0", rows)
    grader = FakeGrader()
    budget = Budget(1.0)
    skipped = asyncio.run(judge.judge_rows("toy", ["gq_rag_ref"], budget,
                                           grader_for=lambda model: grader))
    assert skipped == {}
    assert grader.seen == [("ANSWER: GT01", "The answer is a stale DNS record.")]
    out = common.read_rows("global_q", "judge__toy__gq_rag_ref__r0__gpt-5.4-nano")
    assert [(r["id"], r["scores"]["answer_accuracy"], r["judge"]) for r in out] == [
        ("GT01", 0.75, "gpt-5.4-nano")]
    assert budget.spent == pytest.approx(0.0001)
    asyncio.run(judge.judge_rows("toy", ["gq_rag_ref"], budget,
                                 grader_for=lambda model: grader))
    assert len(grader.seen) == 1


def test_the_judge_without_an_openai_key_fails_with_the_keys_message(raw, monkeypatch,
                                                                      tmp_path):
    monkeypatch.setattr(keys, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("sys.argv", ["judge", "--corpus", "vault-S", "--max-usd", "1"])
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        judge.main()


def test_the_preflight_concurrency_rule():
    header = preflight.ITPM_HEADER
    assert preflight.concurrency({}, "vault-S") == 6
    assert preflight.concurrency({}, "vault-L") == 2
    assert preflight.concurrency({header: "400000"}, "vault-L") == 1
    assert preflight.concurrency({header: "100000"}, "vault-L") == 1
    assert preflight.concurrency({header: "1000000"}, "vault-L") == 4
    assert preflight.concurrency({header: "4000000"}, "vault-L") == 6


def test_a_summary_without_answer_rows_writes_no_answer_table(raw, capsys):
    common.write_table("global_q", "answers", [{"corpus": "vault-S", "arm": "x", **V1}])
    common.write_table("global_q", "coverage", [{"corpus": "vault-S", "n": 1, **V1}])
    summary.main()
    assert "no answer rows: 1 old tables removed" in capsys.readouterr().out
    assert not common.table_path("global_q", "answers").exists()
    assert common.table_path("global_q", "coverage").exists()  # a no-LLM table stays


class FakeRaw:
    def __init__(self) -> None:
        self.headers = {"Anthropic-Ratelimit-Input-Tokens-Limit": "1000000",
                        "Content-Type": "json", "anthropic-ratelimit-requests-limit": "4000"}

    async def parse(self):
        class Used:
            input_tokens, output_tokens = 20, 2
            cache_read_input_tokens = cache_creation_input_tokens = None

        class Message:
            usage = Used()

        return Message()


def test_the_preflight_keeps_the_rate_limit_headers_and_prices_the_call(raw, monkeypatch):
    sent: list[dict] = []

    class Create:
        async def create(self, **body):
            sent.append(body)
            return FakeRaw()

    class Client:
        class messages:  # the SDK's attribute name
            with_raw_response = Create()

    class Chat:
        _async_client = Client()

    monkeypatch.setattr(preflight, "chat", lambda: Chat())
    counts = asyncio.run(preflight.preflight("vault-L", 1.0))
    assert counts["ran"] == 1
    row = common.read_rows("global_q", "preflight__vault-L")[0]
    assert row["headers"] == {"anthropic-ratelimit-input-tokens-limit": "1000000",
                              "anthropic-ratelimit-requests-limit": "4000"}
    assert row["concurrency"] == 4
    assert row["usd"] == pytest.approx((20 * 0.10 + 2 * 0.50) / 1e6)  # Haiku 5.5 per million
    assert sent[0]["max_tokens"] == 16
    assert preflight.concurrency_for("vault-L") == 4


def test_a_grade_whose_metric_failed_is_graded_again(raw):
    write_questions()
    rows = [{"corpus": "toy", "arm": "gq_rag_ref", "repeat": 0, "id": "GT01",
             "reply": "ANSWER: GT01", "answer": "GT01", "primary": 0.5, **V1}]
    common.write_rows("global_q", "answers__toy__gq_rag_ref__r0", rows)
    common.write_rows("global_q", "judge__toy__gq_rag_ref__r0__gpt-5.4-nano",
                      [{"id": "GT01", "scores": {"answer_accuracy": None},
                        "errors": {"answer_accuracy": "parse error"}, "usd": 0.0001, **V1}])
    grader = FakeGrader()
    asyncio.run(judge.judge_rows("toy", ["gq_rag_ref"], Budget(1.0),
                                 grader_for=lambda model: grader))
    assert len(grader.seen) == 1

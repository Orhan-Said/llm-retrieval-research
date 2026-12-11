"""The map-reduce step, the new arms, the summary sets they read, and verbatim
retention. Every model call is a stand-in (next_global_q_toy.RecordingAsk)."""

import asyncio

import pytest
from next_global_q_toy import PARTITION, RecordingAsk, summary_rows, write_partition

from lrr.arms import simple
from lrr.next import common
from lrr.next.global_q import arms, communities, summaries
from lrr.next.global_q.prompts import parse_points


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "toy")
    return tmp_path


def fake(monkeypatch, *replies) -> RecordingAsk:
    ask = RecordingAsk(*replies)
    monkeypatch.setattr(arms, "ask", ask)
    monkeypatch.setattr(simple, "ask", ask)
    return ask


def test_points_parse_and_count_malformed_lines():
    assert parse_points("score: 80 | a\nscore: 0 | b\nnonsense") == ([(80, "a"), (0, "b")], 1)
    assert parse_points("score: 101 | too high\n\nscore: 5 | ok") == ([(5, "ok")], 1)
    many = "\n".join(f"score: {i} | p{i}" for i in range(7))
    assert len(parse_points(many)[0]) == 5


def test_next_fit_packing():
    assert arms.pack([5000, 4000, 3000], 8000) == [[0], [1, 2]]
    assert arms.pack([9000, 100], 8000) == [[0], [1]]
    assert arms.pack([], 8000) == []


def test_the_bm25_arm_reads_as_many_batches_as_the_community_arm_packs():
    assert arms.batches_for(30) == 3
    assert arms.batches_for(247) == 19


def test_bm25_batches_reads_the_stored_partition(raw):
    write_partition()
    assert arms.bm25_batches("toy") == 1


def test_community_arm_maps_each_batch_then_reduces(bench, monkeypatch):
    monkeypatch.setattr(arms, "MAP_BATCH_TOKENS", 3)  # each summary alone in its batch
    ask = fake(monkeypatch, "score: 30 | low point\nscore: 0 | nothing relevant",
               "score: 90 | high point", "Reasoning.\nANSWER: 2")
    rows = summary_rows("C0", 600, 0, ["first report text", "second report text"])
    arm = arms.make_community_arm(rows, repeat=0)
    outcome = asyncio.run(arm(bench, {"id": "GC01", "question": "How many?"}))
    assert len(outcome.calls) == 3
    assert sum(c.usd for c in outcome.calls) == pytest.approx(0.006)
    assert [purpose for _, purpose in ask.seen] == ["map", "map", "answer"]
    reduce_text = ask.human(2)
    assert reduce_text.index("high point") < reduce_text.index("low point")
    assert "nothing relevant" not in reduce_text
    assert outcome.reply.endswith("ANSWER: 2")
    trace = outcome.trace
    assert (trace["batches"], trace["points_total"], trace["points_kept"]) == (2, 3, 2)
    assert trace["partition_sha"] == PARTITION
    assert trace["level"] == "C0"
    assert trace["target"] == 600
    assert trace["map_malformed"] == 0
    assert sorted(outcome.contexts) == ["first report text", "second report text"]


def test_no_point_left_means_not_found_without_a_reduce_call(bench, monkeypatch):
    monkeypatch.setattr(arms, "MAP_BATCH_TOKENS", 3)
    fake(monkeypatch, "score: 0 | nothing relevant")
    arm = arms.make_community_arm(summary_rows("C0", 600, 0, ["one text", "two text"]), 0)
    outcome = asyncio.run(arm(bench, {"id": "GC01", "question": "How many?"}))
    assert outcome.reply == "ANSWER: NOT_FOUND"
    assert len(outcome.calls) == 2


def test_the_reduce_cap_drops_the_lowest_points(monkeypatch):
    monkeypatch.setattr(arms, "MAP_BATCH_TOKENS", 3)
    fake(monkeypatch, "score: 90 | alpha beta gamma\nscore: 40 | delta epsilon zeta",
         "ANSWER: 1")
    _reply, calls, trace = asyncio.run(arms.map_reduce("Q?", ["one text"], reduce_cap=3))
    assert trace["points_kept"] == 1
    assert trace["point_tokens"] == 3
    assert trace["point_tokens_dropped"] > 0
    assert len(calls) == 2


def test_rereduce_makes_one_call_from_stored_points(monkeypatch):
    ask = fake(monkeypatch, "ANSWER: 4")
    reply, calls, trace = asyncio.run(arms.rereduce("Q?", [[10, 0, 0, "d e f"],
                                                          [90, 1, 0, "a b c"]], 3))
    assert len(calls) == 1
    assert ask.seen[0][1] == "answer"
    assert trace["points_kept"] == 1
    assert "a b c" in ask.human(0)
    assert "d e f" not in ask.human(0)
    assert reply == "ANSWER: 4"


def test_the_source_arm_maps_the_raw_community_text(bench, monkeypatch):
    ask = fake(monkeypatch, "score: 70 | Gamma had a mango shortage", "ANSWER: 1")
    arm = arms.make_source_arm(["<note>Gamma text</note>", "<note>Beta text</note>"], 0,
                               PARTITION)
    outcome = asyncio.run(arm(bench, {"id": "GC01", "question": "How many?"}))
    assert len(outcome.calls) == 2  # both texts fit one batch
    assert "Gamma text" in ask.human(0)
    assert "Beta text" in ask.human(0)
    assert outcome.trace["level"] == "source"


def test_the_bm25_arm_sends_its_ranked_chunks_in_rank_order(bench, monkeypatch):
    ask = fake(monkeypatch, "score: 50 | Beta mentions kiwi twice", "ANSWER: 2")
    arm = arms.make_bm25_arm(1)
    outcome = asyncio.run(arm(bench, {"id": "GC02", "question": "kiwi"}))
    assert [purpose for _, purpose in ask.seen] == ["map", "answer"]
    batch = ask.human(0)
    ranked = [i for i, _ in bench.index.bm25("kiwi", 40)]
    assert [bench.index.chunks[i].doc for i in ranked] == ["Beta", "Alpha"]
    assert batch.index("[Beta]") < batch.index("[Alpha]")
    assert outcome.docs == ["Beta", "Alpha"]
    assert outcome.trace["batches"] == 1


def test_a_summary_set_must_cover_every_community(raw):
    write_partition()
    rows = summary_rows("C1", 600, 0, ["a", "b", "c"])
    common.write_rows("global_q", "summaries__toy__C1__t600__s0", rows[:2])
    with pytest.raises(ValueError, match="community 2"):
        summaries.load_set("toy", "C1", 600, 0)
    common.write_rows("global_q", "summaries__toy__C1__t600__s0",
                      [r | {"partition_sha": "other"} for r in rows])
    with pytest.raises(ValueError, match="partition"):
        summaries.load_set("toy", "C1", 600, 0)
    common.write_rows("global_q", "summaries__toy__C1__t600__s0", rows)
    assert [r["summary"] for r in summaries.load_set("toy", "C1", 600, 0)] == ["a", "b", "c"]


def test_an_error_row_does_not_count_as_a_summary(raw):
    write_partition()
    rows = summary_rows("C0", 600, 0, ["a", "b"])
    common.write_rows("global_q", "summaries__toy__C0__t600__s0",
                      [rows[0], rows[1] | {"error": "RateLimitError: slow down"}])
    with pytest.raises(ValueError, match="community 1"):
        summaries.load_set("toy", "C0", 600, 0)


def test_verbatim_retention():
    found = summaries.retention("INC-1 was caused by a stale DNS record",
                                {"root_cause": ["a stale DNS record",
                                                "clock drift between replicas"]})
    assert found["root_cause"] == 0.5
    assert summaries.retention("SEV1 twice", {"severity": ["SEV1", "SEV2"], "chosen": []}) == {
        "severity": 0.5}


def test_a_failed_map_call_waits_for_its_siblings_and_keeps_their_spend(monkeypatch):
    """One of four map calls fails early; the other three finish later and are paid. The
    failed unit's row must count all three, or the stage cap would undercount."""
    from lrr import llm
    from lrr.budget import Budget, Estimate
    from lrr.llm import Call
    from lrr.next.global_q import paid

    monkeypatch.setattr(arms, "MAP_BATCH_TOKENS", 3)  # each text alone in its batch
    started: list[str] = []

    async def slow_ask(messages, purpose, model="fake"):
        started.append(purpose)
        if len(started) == 1:
            await asyncio.sleep(0.01)
            raise RuntimeError("map failed")
        await asyncio.sleep(0.1)
        call = Call(purpose, "fake", 100, 0, 0, 20, 0.1, 0.01)
        llm._RECORDER.get().append(call)
        return "score: 50 | a point", call

    monkeypatch.setattr(arms, "ask", slow_ask)
    rows: list[dict] = []
    budget = Budget(1.0)

    async def work(_unit: str) -> dict:
        await arms.map_reduce("Q?", ["one text", "two text", "three text", "four text"])
        return {"usd": 0.0}

    counts = asyncio.run(paid.run_units(
        ["GC01"], work, lambda _u, error, calls: paid.failure(error, calls), rows.append,
        budget, Estimate(0.1), 1))
    assert counts["errors"] == 1
    assert rows[0]["error"] == "RuntimeError: map failed"
    assert len(rows[0]["calls"]) == 3
    assert rows[0]["usd"] == pytest.approx(0.03)
    assert budget.spent == pytest.approx(0.03)

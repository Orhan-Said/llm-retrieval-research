"""The stage caps, the per-question quotes the first reservations come from, the source
arm's quote under the arm's own shuffles, and the stage quote of the small vault."""

import asyncio

import pytest
from next_global_q_toy import QUESTIONS, RecordingAsk

from lrr import estimates
from lrr.corpus import ROOT
from lrr.next import common
from lrr.next.global_q import arms, communities, costs, questions, settings
from lrr.prices import cost

COMMUNITIES = {"C0": [60, 20], "C1": [40, 20, 20]}


def test_the_stage_caps_add_up_to_the_total():
    assert sum(settings.STAGE_CAPS.values()) == settings.TOTAL_CAP == 12.00


def test_the_quote_lists_the_six_primary_arms(bench):
    rows = costs.quote(bench, QUESTIONS, COMMUNITIES, 16000)
    assert [row["arm"] for row in rows] == list(settings.PRIMARY_ARMS)
    by_arm = {row["arm"]: row for row in rows}
    assert by_arm["gq_rag_ref"]["usd"] == estimates.first_estimate("graph_expand", bench,
                                                                   QUESTIONS)
    assert by_arm["long_context"]["usd"] == estimates.first_estimate("long_context", bench,
                                                                     QUESTIONS)
    # Three C1 summaries of 600 tokens fit one batch: one map call and the reduce.
    assert by_arm["gq_community_c1_t600"]["calls"] == 2
    assert by_arm["gq_bm25_mr"]["calls"] == 2
    assert by_arm["gq_source_mr"]["calls"] == 2


def test_map_reduce_prompts_add_the_batches_and_the_points():
    prompts = costs.map_reduce_prompts([8000, 4000], question=10)
    map_tokens = costs.count_tokens(costs.MAP)
    reduce_tokens = costs.count_tokens(costs.REDUCE)
    assert [p.fresh for p in prompts] == [map_tokens + 8000 + 10 + costs.WRAPPER,
                                          map_tokens + 4000 + 10 + costs.WRAPPER,
                                          reduce_tokens + 2 * costs.POINT_TOKENS + 10
                                          + costs.WRAPPER]


def test_a_build_quote_prices_one_call_per_community():
    system = costs.count_tokens(costs.SUMMARY.format(words=450))
    expected = cost("claude-haiku-5-5", system + 1000, 0, 0, 1500) + cost(
        "claude-haiku-5-5", system + 3000, 0, 0, 1500)
    assert costs.build_quote([1000, 3000], 1500, 600) == pytest.approx(expected)


def test_the_judge_of_this_follow_up_is_the_studys_judge():
    from lrr.judge import JUDGE

    assert settings.JUDGE == JUDGE


def test_the_source_quote_packs_the_texts_in_the_arms_own_shuffles(monkeypatch):
    monkeypatch.setattr(costs, "MAP_BATCH_TOKENS", 50)
    qs = [{"id": "GC07", "question": "How many?"}, {"id": "GC02", "question": "How many?"}]
    # In community order [40, 20, 20] packs into 2 batches. The seeded shuffles put the
    # 40-token text last, last and in the middle for GC07 (repeats 0 to 2), and first,
    # in the middle and in the middle for GC02; in the middle it costs a third batch.
    counts = [len(batches) for batches in costs.shuffled_batches([40, 20, 20], qs, 3)]
    assert counts == [2, 2, 3, 2, 3, 3]
    prompt_sets = costs.prompt_sets("gq_source_mr", None, qs, {"C1": [40, 20, 20]}, 3)
    assert [len(p) for p in prompt_sets] == [3, 3, 4, 3, 4, 4]  # maps and the reduce


def test_the_source_arm_sends_the_batches_the_quote_counts(bench, monkeypatch):
    monkeypatch.setattr(arms, "MAP_BATCH_TOKENS", 50)
    monkeypatch.setattr(arms, "count_tokens", len)
    ask = RecordingAsk("score: 50 | a point", "score: 50 | a point", "score: 50 | a point",
                       "ANSWER: 1")
    monkeypatch.setattr(arms, "ask", ask)
    arm = arms.make_source_arm(["x" * 40, "y" * 20, "z" * 20], 2, "p")
    asyncio.run(arm(bench, {"id": "GC07", "question": "How many?"}))
    assert [purpose for _, purpose in ask.seen] == ["map", "map", "map", "answer"]


@pytest.mark.skipif(not (ROOT / "data" / "vault" / "S" / "MANIFEST.json").exists(),
                    reason="data/vault/S is not generated")
def test_the_small_vault_stage_quote(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    questions.write("vault-S")
    base = {"code": "aaaa111111", "commit": "abc1234"}
    common.write_rows("global_q", "communities__vault-S",
                      [row | base for row in communities.build("vault-S")])
    rows = {row["arm"]: row for row in costs.stage_quote("vault-S")}
    # The source arm packs the 30 C1 texts in 10 to 12 batches over the 24 questions and
    # 3 repeats (mean 10.56); in community order it would be 11.
    batches = costs.shuffled_batches(costs.level_sizes("vault-S")["C1"],
                                     questions.load("vault-S"), 3)
    assert round(sum(len(b) for b in batches) / len(batches), 2) == 10.56
    assert rows["gq_source_mr"]["calls_per_q"] == pytest.approx(11.56, abs=0.005)
    assert (rows["gq_community_c1_t600"]["calls_per_q"], rows["gq_bm25_mr"]["calls_per_q"]) == (
        4, 4)
    assert rows["C1_t600"]["communities"] == 30
    # The stage plan's typical total: six arms over 24 questions and 3 repeats, the two
    # length variants once, and the builds (design: about 2.73 with 10.47 source batches).
    assert round(sum(row["stage_typical_usd"] for row in rows.values()), 2) == 2.72

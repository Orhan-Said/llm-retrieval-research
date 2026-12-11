import pytest

from lrr.prices import check_independent, cost


def test_cost_adds_each_kind_of_token_at_its_own_price():
    # 1M fresh input at $0.10, 1M output at $0.50
    assert cost("claude-haiku-5-5", 50_000, 0, 0, 0) == pytest.approx(0.005)
    assert cost("claude-haiku-5-5", 0, 0, 0, 1_000_000) == pytest.approx(0.50)
    assert cost("gpt-5.4-nano", 1_000_000, 1_000_000, 0, 1_000_000) == pytest.approx(1.47)


def test_cached_reads_cost_a_tenth_and_cache_writes_a_quarter_more():
    assert cost("claude-haiku-5-5", 0, 80_000, 0, 0) == pytest.approx(0.0008)
    assert cost("claude-haiku-5-5", 0, 0, 80_000, 0) == pytest.approx(0.01)


def test_prompts_over_100k_tokens_use_the_long_rate_card():
    short = cost("claude-haiku-5-5", 100_000, 0, 0, 1000)
    long = cost("claude-haiku-5-5", 100_001, 0, 0, 1000)
    assert short == pytest.approx(0.0105)
    assert long == pytest.approx(5 * (100_001 * 0.10 + 1000 * 0.50) / 1e6)
    # cached tokens count toward the prompt length that picks the rate card
    assert cost("claude-haiku-5-5", 1, 100_000, 0, 0) == pytest.approx(5 * (0.10 + 1000) / 1e6)


def test_a_judge_from_the_generators_vendor_is_refused():
    check_independent("claude-haiku-5-5", "gpt-5.4-nano")
    with pytest.raises(ValueError, match="both openai"):
        check_independent("gpt-5.4-mini", "gpt-5.4-nano")

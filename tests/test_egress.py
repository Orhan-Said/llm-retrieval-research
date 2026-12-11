"""The paid stages talk to the two model providers and to nobody else. Two libraries
would report elsewhere: Ragas posts usage events unless told not to, and LangChain
sends whole prompts to LangSmith when the shell asks for tracing."""

import requests
from langsmith import utils as langsmith_utils
from ragas import _analytics

from lrr import egress, judge_client, keys, llm

TRACING = ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING",
           "LANGCHAIN_TRACING_V2")


def ask_for_reporting(monkeypatch) -> list[tuple]:
    """A shell that asks for everything, and a recorder in place of the network."""
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "false")
    for name in TRACING:
        monkeypatch.setenv(name, "true")
    _analytics.do_not_track.cache_clear()
    langsmith_utils.get_env_var.cache_clear()  # pyright: ignore[reportFunctionMemberAccess]
    posted: list[tuple] = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: posted.append((a, k)))
    return posted


def reporting_is_off(posted: list[tuple]) -> bool:
    _analytics.track(_analytics.BaseEvent(event_type="test"))
    return posted == [] and langsmith_utils.tracing_is_enabled() is False


def test_the_recorder_sees_a_usage_event_when_nothing_switches_it_off(monkeypatch):
    posted = ask_for_reporting(monkeypatch)
    _analytics.track(_analytics.BaseEvent(event_type="test"))
    assert [args[0] for args, _ in posted] == ["https://t.explodinggradients.com"]
    assert langsmith_utils.tracing_is_enabled() is True


def test_usage_tracking_and_tracing_are_switched_off_whatever_the_shell_says(monkeypatch):
    posted = ask_for_reporting(monkeypatch)
    egress.quiet()
    assert reporting_is_off(posted)


def test_building_the_generator_client_switches_reporting_off(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=test-from-file\n")
    monkeypatch.setattr(keys, "ENV_FILE", env_file)
    posted = ask_for_reporting(monkeypatch)
    llm.chat.cache_clear()
    try:
        llm.chat()
        assert reporting_is_off(posted)
    finally:
        llm.chat.cache_clear()


def test_building_the_judge_client_switches_reporting_off(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=test-from-file\n")
    monkeypatch.setattr(keys, "ENV_FILE", env_file)
    posted = ask_for_reporting(monkeypatch)
    judge_client.metered_client()
    assert reporting_is_off(posted)

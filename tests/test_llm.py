import os

import pytest
from anthropic.types import Message
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from lrr import keys, llm
from lrr.llm import Call, record, recording


def anthropic_message(stop_reason: str, **usage) -> Message:
    """A reply as the Anthropic SDK parses it from the wire."""
    return Message.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
        "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                    {"type": "text", "text": "ANSWER: Beta"}],
        "stop_reason": stop_reason, "stop_sequence": None, "usage": usage})


def formatted(message: Message) -> AIMessage:
    """What ChatAnthropic hands back before langchain_core merges `llm_output`
    (the API's usage dict) into response_metadata: only usage_metadata is set."""
    model = llm.ChatAnthropic(model_name="claude-haiku-5-5", api_key=SecretStr("test-not-a-key"),
                              timeout=None, stop=None)
    reply = model._format_output(message).generations[0].message
    assert isinstance(reply, AIMessage)
    return reply


def test_the_cap_leaves_room_for_thinking_without_needing_streaming():
    assert llm.MAX_TOKENS == 16_000


def test_record_prices_a_real_reply_from_usage_metadata_when_the_usage_dict_is_absent():
    reply = formatted(anthropic_message("end_turn", input_tokens=1000, output_tokens=400,
                                        cache_read_input_tokens=80_000,
                                        cache_creation_input_tokens=0))
    assert "usage" not in reply.response_metadata
    call = record(reply, "answer", 1.0)
    assert (call.fresh_input, call.cache_read, call.cache_write, call.output) == (
        1000, 80_000, 0, 400)
    assert call.usd == pytest.approx((1000 * 0.10 + 80_000 * 0.010 + 400 * 0.50) / 1e6)
    assert call.stop_reason == "end_turn"


def test_record_counts_cache_writes_from_usage_metadata():
    reply = formatted(anthropic_message("end_turn", input_tokens=50, output_tokens=10,
                                        cache_read_input_tokens=0,
                                        cache_creation_input_tokens=60_000))
    call = record(reply, "answer", 1.0)
    assert (call.fresh_input, call.cache_read, call.cache_write) == (50, 0, 60_000)
    assert call.usd == pytest.approx((50 * 0.10 + 60_000 * 0.125 + 10 * 0.50) / 1e6)


def test_a_reply_cut_off_at_max_tokens_is_recorded_as_such():
    reply = formatted(anthropic_message("max_tokens", input_tokens=10, output_tokens=16_000))
    call = record(reply, "answer", 1.0)
    assert call.stop_reason == "max_tokens"
    assert call.output == 16_000


def test_the_stop_reason_is_read_from_merged_metadata_too():
    message = AIMessage(content="x", response_metadata={
        "stop_reason": "tool_use", "usage": {"input_tokens": 1, "output_tokens": 2}})
    assert record(message, "agent", 0.1).stop_reason == "tool_use"


def test_record_adds_every_call_to_the_recorder_of_the_question_in_flight():
    message = AIMessage(content="x", response_metadata={"usage": {
        "input_tokens": 100, "output_tokens": 10}})
    record(message, "outside", 0.1)  # no recorder: nothing to add to
    with recording() as calls:
        first = record(message, "rewrite", 0.1)
        second = record(message, "answer", 0.1)
    record(message, "after", 0.1)
    assert calls == [first, second]
    assert [c.purpose for c in calls] == ["rewrite", "answer"]


def test_a_call_defaults_to_no_stop_reason_for_hand_made_records():
    assert Call("answer", "fake", 1, 0, 0, 1, 0.1, 0.5).stop_reason == ""


def test_the_client_gets_the_key_from_the_env_file_explicitly(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=test-from-file\n")
    monkeypatch.setattr(keys, "ENV_FILE", env_file)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-from-shell")
    llm.chat.cache_clear()
    try:
        model = llm.chat()
        assert model.anthropic_api_key.get_secret_value() == "test-from-file"
        assert model.max_tokens == 16_000
    finally:
        llm.chat.cache_clear()


def test_settings_exported_in_the_shell_do_not_reach_the_generator_client(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=test-from-file\n")
    monkeypatch.setattr(keys, "ENV_FILE", env_file)
    shell = {"ANTHROPIC_BASE_URL": "https://gateway.invalid",
             "ANTHROPIC_PROXY": "http://proxy.invalid:8080",
             "ANTHROPIC_CUSTOM_HEADERS": "x-shell-header: from-the-shell",
             "ANTHROPIC_AUTH_TOKEN": "test-shell-token"}
    for name, value in shell.items():
        monkeypatch.setenv(name, value)
    llm.chat.cache_clear()
    try:
        model = llm.chat()
        client = model._async_client
        headers = {name.lower(): value for name, value in client.default_headers.items()}
        assert model.anthropic_proxy is None
        assert str(client.base_url).rstrip("/") == "https://api.anthropic.com"
        assert "x-shell-header" not in headers
        assert (client.api_key, client.auth_token) == ("test-from-file", None)
        assert {name: os.environ.get(name) for name in shell} == shell  # put back afterwards
    finally:
        llm.chat.cache_clear()

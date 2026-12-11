import pytest
from langchain_core.messages import AIMessage

from lrr.arms.simple import rewrites
from lrr.llm import MissingUsage, record, text_of
from lrr.prompts import (
    VAULT,
    WIKIPEDIA,
    agent,
    closed_book,
    hyde,
    multi_query,
    parse_answer,
    question_block,
    source_for,
    with_context,
)


def test_parse_answer_takes_the_last_answer_line():
    reply = "First I thought ANSWER: Beta\nbut the note says otherwise.\nANSWER: Alpha"
    assert parse_answer(reply) == "Alpha"


def test_parse_answer_accepts_markdown_bold_and_odd_case():
    assert parse_answer("**Answer:** 2024-03-01") == "2024-03-01"
    assert parse_answer("**ANSWER: NOT_FOUND**") == "NOT_FOUND"


def test_parse_answer_is_none_when_the_line_is_missing():
    assert parse_answer("The answer is Alpha.") is None


def test_question_block_numbers_the_notes_and_ends_with_the_question():
    block = question_block("Who leads Alpha?", ["[Alpha]\ntext", "[Delta]\nmore"])
    assert block == ("<note 1>\n[Alpha]\ntext\n</note 1>\n\n<note 2>\n[Delta]\nmore\n</note 2>"
                     "\n\nQuestion: Who leads Alpha?")


def test_rewrites_drop_list_markers_but_keep_digits_inside_a_query():
    text = "1. root cause of INC-1083\n- owner of thevlae-cache 2\n\n3) budget 2024\n4. extra"
    assert rewrites(text) == ["root cause of INC-1083", "owner of thevlae-cache 2",
                              "budget 2024"]


def test_text_of_keeps_text_blocks_and_drops_thinking_and_tool_calls():
    message = AIMessage(content=[
        {"type": "thinking", "thinking": "hidden", "signature": "x"},
        {"type": "text", "text": "Alpha is led by Delta.\n"},
        {"type": "tool_use", "id": "t1", "name": "read_note", "input": {}},
        {"type": "text", "text": "ANSWER: Delta"}])
    assert text_of(message) == "Alpha is led by Delta.\nANSWER: Delta"
    assert text_of(AIMessage(content="plain")) == "plain"


def test_record_reads_the_api_usage_and_prices_it():
    message = AIMessage(content="x", response_metadata={"usage": {
        "input_tokens": 1000, "cache_read_input_tokens": 80_000,
        "cache_creation_input_tokens": 0, "output_tokens": 400}})
    call = record(message, "answer", 1.23456)
    assert (call.fresh_input, call.cache_read, call.cache_write, call.output) == (
        1000, 80_000, 0, 400)
    assert call.seconds == 1.2346
    # 1000 * 0.10 + 80000 * 0.01 + 400 * 0.50, per million
    assert call.usd == (1000 * 0.10 + 80_000 * 0.01 + 400 * 0.50) / 1e6


def test_record_refuses_a_reply_without_any_usage_instead_of_pricing_it_at_zero():
    with pytest.raises(MissingUsage, match="no token usage"):
        record(AIMessage(content="x"), "answer", 0.1)


VAULT_RULES = """\
Finish with one line in exactly this form:
ANSWER: <the answer and nothing else>

Rules for that line:
- A person, team, project, note or other named thing: its name exactly as written.
- A date: YYYY-MM-DD.
- A number or an amount: digits only, no units, no thousands separators.
- Several items: separate them with "; ".
"""


def test_the_vault_keeps_its_prompt_and_its_strict_answer_formats():
    assert with_context(VAULT) == (
        "You answer questions about an organisation's internal notes. Use only the notes "
        "given to you. They are the only source of truth, and they may not contain the "
        'answer. [[Name]] is a link to the note with that title; [[Name|label]] shows '
        '"label" but points to "Name".\n\n' + VAULT_RULES
        + "- If the answer is not there: NOT_FOUND. Do not guess.")


def test_the_public_set_is_described_as_wikipedia_and_asks_for_the_span_as_written():
    assert with_context(WIKIPEDIA) == (
        "You answer questions about passages from Wikipedia. Use only the passages given "
        "to you. They are the only source of truth, and they may not contain the answer."
        "\n\nFinish with one line in exactly this form:\n"
        "ANSWER: <the answer and nothing else>\n\nRules for that line:\n"
        "- The shortest phrase that answers the question, written exactly as the passages "
        "write it.\n"
        "- Do not reformat dates or numbers: copy them as the passages write them.\n"
        "- If the answer is not there: NOT_FOUND. Do not guess.")


NEUTRAL = ("You answer questions. You have not been given any documents: answer from what "
           "you know.\n\n")


def test_closed_book_is_the_same_neutral_text_on_both_corpora():
    vault, public = closed_book(VAULT), closed_book(WIKIPEDIA)
    assert vault.startswith(NEUTRAL) and public.startswith(NEUTRAL)
    assert vault == NEUTRAL + VAULT_RULES + "- If you do not know the answer: NOT_FOUND."
    assert public.endswith(
        "- The shortest phrase that answers the question.\n"
        "- Write a date or a number the way running text writes it; do not reformat it "
        "(no YYYY-MM-DD).\n"
        "- If you do not know the answer: NOT_FOUND.")
    assert "organisation" not in vault + public and "notes" not in vault + public


def test_no_public_prompt_calls_wikipedia_an_organisations_notes():
    texts = [with_context(WIKIPEDIA), closed_book(WIKIPEDIA), agent(WIKIPEDIA),
             hyde(WIKIPEDIA), multi_query(WIKIPEDIA)]
    assert [("organisation" in t, "YYYY-MM-DD" in t and "no YYYY" not in t) for t in texts] == [
        (False, False)] * 5
    assert hyde(WIKIPEDIA).startswith("Write a short passage, three or four sentences, that "
                                      "could appear in a Wikipedia article")


def test_the_vault_agent_and_rewrite_prompts_are_unchanged():
    assert agent(VAULT).startswith(
        "You answer questions about an organisation's internal notes, a vault of linked "
        "Markdown files. You cannot see the notes: use the tools to find and read them.")
    assert agent(VAULT).endswith("- If the answer is not there: NOT_FOUND. Do not guess.")
    assert hyde(VAULT).startswith("Write a short passage, three or four sentences, that "
                                  "could appear in an organisation's internal notes")
    assert "find every note needed" in multi_query(VAULT)
    assert "find every passage needed" in multi_query(WIKIPEDIA)


def test_the_prompts_follow_the_corpus():
    assert source_for("vault-S", is_vault=True) is VAULT
    assert source_for("toy", is_vault=True) is VAULT
    assert source_for("musique", is_vault=False) is WIKIPEDIA
    with pytest.raises(ValueError, match="no prompts for corpus 'other'"):
        source_for("other", is_vault=False)

"""The added text of the same_subject follow-up: mention sentences, their insertion and
removal, asides and the stem rule (lrr.next.same_subject.mentions, pool, stems)."""

import random
import re

import pytest

from lrr.corpus import Chunk, count_tokens, load_questions
from lrr.next.same_subject import mentions
from lrr.next.same_subject.pool import NEUTRAL
from lrr.next.same_subject.settings import MONTHS, TEMPLATES, WEEKDAYS
from lrr.next.same_subject.stems import chunk_df, question_stems, stems
from lrr.vault.parse import parse_note
from lrr.vault.world import ALIASES

NOTE = "---\ntype: x\n---\n\n# T\n\nBody.\n"


def test_render_in_both_modes():
    assert mentions.render("Project Vluho", "text", 0) == "Jotted Project Vluho on a sticky note."
    assert (mentions.render("Project Vluho", "link", 3)
            == "[[Project Vluho]] surfaced in hallway chatter.")


def test_insert_and_strip_give_the_note_back():
    grown = mentions.insert_after_title(NOTE, "T", "Jotted Project Vluho on a sticky note.")
    assert grown == ("---\ntype: x\n---\n\n# T\n\nJotted Project Vluho on a sticky note.\n\n"
                     "Body.\n")
    assert mentions.strip_mention(grown, "T") == (NOTE, "Jotted Project Vluho on a sticky note.")
    assert mentions.strip_mention(NOTE, "T") == (NOTE, None)


def test_insert_needs_the_title_line_once():
    with pytest.raises(ValueError, match="Other: the title line"):
        mentions.insert_after_title(NOTE, "Other", "S.")


def test_only_link_mode_adds_a_link(tmp_path):
    for mode, links in (("link", ["Project Vluho"]), ("text", [])):
        text = mentions.insert_after_title(NOTE, "T", mentions.render("Project Vluho", mode, 1))
        path = tmp_path / f"{mode}.md"
        path.write_text(text)
        assert parse_note(path, tmp_path).links == links


def test_mentioned_project_and_name_removal():
    sentence = mentions.render("Project Giapu", "link", 5)
    assert mentions.mentioned(sentence) == "Project Giapu"
    assert mentions.without_name(sentence) == "Scribbled  in a notebook."


def test_stems_shared_with_the_questions():
    asked = question_stems(load_questions("vault-S"))
    bare = [t.format(p="") for t in TEMPLATES]
    assert frozenset().union(*stems(bare)) & asked == {"a", "in", "on", "the", "to"}
    both = frozenset().union(*stems([*bare, *NEUTRAL]))
    assert both & asked == {"a", "by", "for", "in", "is", "on", "the", "to"}


def test_stems_are_porter_stems():
    assert stems(["Paegatrus incidents related", "the"]) == [
        frozenset({"paegatru", "incid", "relat"}), frozenset({"the"})]


def test_chunk_df_counts_chunks_not_words():
    chunks = [Chunk("a#0", "a", 0, "Vluho Vluho incident", 3),
              Chunk("b#0", "b", 0, "incidents of Giapu", 3)]
    assert chunk_df(chunks, ["Vluho", "incident", "giapu", "Paegatrus"]) == {
        "Vluho": 1, "incident": 2, "giapu": 1, "Paegatrus": 0}


def test_neutral_pool_holds_nothing_a_question_could_match():
    answers = {a.lower() for q in load_questions("vault-S") for a in q.get("answer", [])
               if len(a) >= 3}
    assert len(NEUTRAL) == 48
    assert len(set(NEUTRAL)) == 48
    for sentence in NEUTRAL:
        low = sentence.lower()
        assert not re.search(r"\d", sentence)
        assert not any(re.search(rf"\b{w}\b", low) for w in (*WEEKDAYS, *MONTHS))
        assert not any(a.lower() in low for a in ALIASES)
        assert not any(re.search(rf"\b{re.escape(a)}\b", low) for a in answers)


def test_aside_text_starts_like_an_aside_and_is_long_enough():
    text = mentions.aside_text("Aside 00001", None, 40, NEUTRAL, random.Random(0))
    assert text.startswith("---\ntype: aside\ntags:\n- aside\n---\n\n# Aside 00001\n\n")
    assert count_tokens(text) >= 40
    head, mention, sentences = mentions.aside_parts(text)
    assert head == "# Aside 00001"
    assert mention is None
    assert sentences and set(sentences) <= set(NEUTRAL)


def test_text_and_link_asides_differ_only_by_brackets():
    text_mode = mentions.render("Project Vluho", "text", 2)
    link_mode = mentions.render("Project Vluho", "link", 2)
    a = mentions.aside_text("Aside 00002", text_mode, 120, NEUTRAL, random.Random(5))
    b = mentions.aside_text("Aside 00002", link_mode, 120, NEUTRAL, random.Random(5),
                            sizing=text_mode)
    assert b.replace("[[", "").replace("]]", "") == a
    assert mentions.aside_parts(b)[1] == link_mode
    assert count_tokens(a) >= 120

"""Heading paths and headed passage texts of the embed_gap follow-up, on a toy note
whose chunk ids, token counts and offsets were read from the real chunker."""

import dataclasses

import pytest

from lrr.corpus import chunk_documents
from lrr.next.embed_gap import text

TITLE = "Team Kiwi Handbook"
DOC = ("---\ntype: handbook\n---\n\n# Team Kiwi Handbook\n\n" + "alpha " * 200
       + "\n\n## Onboarding\n\n" + "beta " * 200 + "\n\n## Reviews and deploys\n\n"
       + "gamma " * 50)


@pytest.fixture(scope="module")
def chunks():
    return chunk_documents({TITLE: DOC}, 256, 32)


def test_the_toy_note_chunks_as_measured(chunks):
    assert [c.id for c in chunks] == [f"{TITLE}#0", f"{TITLE}#1", f"{TITLE}#2"]
    assert [c.tokens for c in chunks] == [211, 204, 56]
    assert text.locate(DOC, chunks) == [0, 1248, 2265]


def test_each_chunk_gets_the_title_and_the_section_it_starts_in(chunks):
    offsets = text.locate(DOC, chunks)
    paths = [text.heading_path(c, DOC, o) for c, o in zip(chunks, offsets, strict=True)]
    assert paths == [(TITLE,), (TITLE, "Onboarding"), (TITLE, "Reviews and deploys")]
    assert text.header_line((TITLE, "Onboarding")) == "Team Kiwi Handbook > Onboarding"


def test_headed_texts_per_rule(chunks):
    headed = text.headed_texts({TITLE: DOC}, chunks, "PH")
    assert headed[1].startswith("Team Kiwi Handbook > Onboarding\n\n## Onboarding")
    assert headed[0].startswith("Team Kiwi Handbook\n\n---")
    later_only = text.headed_texts({TITLE: DOC}, chunks, "PHm")
    assert later_only[0] == chunks[0].text
    assert later_only[1] == headed[1]
    assert text.headed_texts({TITLE: DOC}, chunks, "P0") == [c.text for c in chunks]


def test_heading_at_reads_back_to_the_last_second_level_heading():
    assert text.heading_at(DOC, 500) is None
    assert text.heading_at(DOC, 1248) == "Onboarding"
    assert text.heading_at(DOC, 2264) == "Onboarding"


def test_a_chunk_that_is_not_in_its_note_stops_the_run(chunks):
    stray = dataclasses.replace(chunks[1], text="not in the note at all")
    with pytest.raises(ValueError, match="not found"):
        text.locate(DOC, [chunks[0], stray])


def test_a_third_level_heading_is_refused_rather_than_guessed(chunks):
    deeper = DOC.replace("\n\n## Onboarding\n\n", "\n\n## Onboarding\n### Deeper\n\n")
    with pytest.raises(ValueError, match="###"):
        text.heading_path(chunks[0], deeper, 0)


def test_boundaries_hold_for_headed_texts_and_catch_a_changed_body(chunks):
    headed = text.headed_texts({TITLE: DOC}, chunks, "PH")
    text.check_boundaries(chunks, headed, "PH")
    text.check_boundaries(chunks, text.headed_texts({TITLE: DOC}, chunks, "PHm"), "PHm")
    changed = [headed[0], headed[1].replace("beta", "BETA", 1), headed[2]]
    with pytest.raises(ValueError, match=f"{TITLE}#1"):
        text.check_boundaries(chunks, changed, "PH")


def test_headed_chunks_keep_ids_docs_and_positions(chunks):
    headed = text.headed_chunks({TITLE: DOC}, chunks)
    assert [(c.id, c.doc, c.position) for c in headed] == [
        (c.id, c.doc, c.position) for c in chunks]
    assert headed[2].text == "Team Kiwi Handbook > Reviews and deploys\n\n" + chunks[2].text
    # The header adds tokens; the count is redone with the corpus tokenizer (56 before).
    assert headed[2].tokens == 65

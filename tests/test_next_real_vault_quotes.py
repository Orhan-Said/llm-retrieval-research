"""Quote and span verification: a quote from a model reply is found in the note after link and
emphasis markup is read the way a person sees it, then mapped back to raw offsets."""

import pytest

from lrr.next.real_vault import quotes

NOTE = "> See **[[Filters#Due|due filters]]** and `done`.\n| a | [[B\\|bee]] |"


def test_plain_reads_links_emphasis_callouts_and_tables_as_shown():
    plain, offsets = quotes.plain_map(NOTE)
    assert plain == "see due filters and done. a bee"
    assert len(offsets) == len(plain)
    assert NOTE[offsets[plain.index("due")]:offsets[plain.index("due")] + 3] == "due"


def test_a_quote_maps_back_to_raw_offsets():
    assert quotes.verify_quote(NOTE, "See due filters and done") == (2, 47)
    assert NOTE[2:47] == "See **[[Filters#Due|due filters]]** and `done"
    assert quotes.verify_quote(NOTE, "a bee") is None  # two words
    assert quotes.verify_quote(NOTE, "and done. a bee") == (38, 64)
    assert quotes.verify_quote(NOTE, "See due filters or done") is None


def test_a_link_without_display_text_reads_as_its_page_and_heading():
    plain, _ = quotes.plain_map("Go to [[Tasks Api#Search]] now")
    assert plain == "go to tasks api search now"


def test_a_quote_over_forty_words_is_refused():
    note = " ".join(f"w{i}" for i in range(50))
    assert quotes.verify_quote(note, " ".join(f"w{i}" for i in range(40))) is not None
    assert quotes.verify_quote(note, " ".join(f"w{i}" for i in range(41))) is None


@pytest.mark.parametrize(("context", "span", "expected"), [
    ((0, 20), (10, 30), True), ((0, 19), (10, 30), False), ((12, 18), (10, 30), False),
    ((0, 100), (10, 30), True), ((30, 40), (10, 30), False)])
def test_a_context_covers_a_span_when_it_holds_at_least_half_of_it(context, span, expected):
    assert quotes.covers(context, span) is expected

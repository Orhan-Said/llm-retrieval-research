"""The figures of the pinned Tasks docs checkout, as the design measured them with a
prototype. Skipped when the checkout (git-ignored, made by scripts/fetch_next.sh) is
absent. If a figure moves, find the rule that differs before changing a literal."""

import pytest

from lrr.next.real_vault import draw, figures, notes
from lrr.next.real_vault.settings import CHECKOUT, DOCS_COMMIT, DOCS_ROOT

pytestmark = pytest.mark.skipif(not DOCS_ROOT.exists(), reason="Tasks docs checkout absent")


@pytest.fixture(scope="module")
def rv():
    return notes.load_real_vault(DOCS_ROOT)


@pytest.fixture(scope="module")
def row(rv):
    return figures.real_figures(rv, notes.load_real_vault(DOCS_ROOT, notes.drop_fences))


def test_the_checkout_sits_at_the_pinned_commit():
    if (CHECKOUT / ".git").exists():
        assert notes.check_checkout(CHECKOUT, DOCS_COMMIT) == DOCS_COMMIT


def test_notes_links_and_chunks(row):
    assert (row["files"], row["notes"], row["left_out"]) == (122, 108, 14)
    assert (row["links"], row["unresolved"], row["ambiguous"]) == (655, 0, 0)
    assert (row["chunks"], row["child_chunks"], row["nocode_chunks"]) == (1211, 5146, 1037)
    assert row["tokens"] == 195832
    assert (row["note_embeds"], row["same_note_heading_links"]) == (26, 132)
    assert (row["link_occurrences"], row["display_occurrences"]) == (1247, 563)
    assert round(row["code_token_share"], 3) == 0.153


def test_display_text_rarely_names_a_target_with_words_it_lacks(row):
    assert (row["display_triples"], row["display_title_filter"],
            row["display_text_filter"]) == (398, 66, 5)
    assert (row["display_title_all_in_text"], row["display_title_exact"]) == (64, 44)


def test_draw_pools(rv):
    assert len(draw.drawable(rv)) == 86
    pools = draw.candidates(rv)
    assert [len(pools[s].pool) for s in ("note/fact", "link/hop", "backlink/pages_linking",
                                          "folder/two_notes")] == [86, 98, 12, 268]
    assert pools["link/hop"].candidates == 389
    assert pools["link/hop"].removed == {"b_names_a": 230, "b_title_one_term": 61}
    assert pools["backlink/pages_linking"].removed == {"b_links_linker": 14,
                                                       "b_names_linker": 4}


def test_every_note_keeps_a_chunk_without_code():
    nocode = notes.load_real_vault(DOCS_ROOT, notes.drop_fences)
    assert min(len(text.split()) for text in nocode.docs.values()) > 0

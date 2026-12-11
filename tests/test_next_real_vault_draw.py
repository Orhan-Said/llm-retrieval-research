"""The seeded draw of question slots: which notes may be drawn, the filters that make
a link question need its link, and the order in which candidates fill the slots."""

import pytest
from next_real_vault_toy import words, write_folder

from lrr.next.real_vault import draw, notes

PROSE = words(150)
VAULT = {
    "Due Dates.md": f"{PROSE} See [[Start Dates]], [[Filters]] and [[Scheduled Dates]].",
    "Start Dates.md": f"{PROSE} Unlike Due Dates, see [[Scheduled Dates]] and [[Filters]].",
    "Filters.md": f"{PROSE} Start dates are explained elsewhere.",
    "Scheduled Dates.md": f"{PROSE} Compare [[Start Dates]].",
    "About Dates.md": f"{PROSE} [[Due Dates]]",
    "Short.md": "A few words. [[Due Dates]]",
    "What is New/Changelog.md": f"{PROSE} [[Due Dates]]",
}
PLAN = (("factoid", "note/fact", 2, "factoid"), ("multi-hop", "link/hop", 2, "multi-hop"))


def fact(note):
    return draw.Candidate("note/fact", (note,))


def hop(a, b):
    return draw.Candidate("link/hop", (a, b))


@pytest.fixture
def pools(tmp_path):
    return draw.candidates(notes.load_real_vault(write_folder(tmp_path, VAULT)))


def test_only_long_notes_outside_indexes_and_release_notes_are_drawable(tmp_path):
    rv = notes.load_real_vault(write_folder(tmp_path, VAULT))
    assert draw.drawable(rv) == ["Due Dates", "Filters", "Scheduled Dates", "Start Dates"]
    assert draw.prose_words("---\na: b\n---\nTwo words `code here` <!-- c d -->") == 2


def test_link_pairs_lose_targets_that_name_the_start_or_have_a_one_word_title(pools):
    hop_pool = pools["link/hop"]
    assert hop_pool.candidates == 6
    assert hop_pool.removed == {"b_names_a": 4, "b_title_one_term": 1}
    assert hop_pool.pool == [hop("Due Dates", "Scheduled Dates")]


def test_backlink_targets_lose_those_that_link_back_or_name_a_linker(pools):
    back = pools["backlink/pages_linking"]
    assert back.candidates == 4
    assert back.removed == {"b_links_linker": 2, "b_names_linker": 1}
    assert back.pool == [draw.Candidate("backlink/pages_linking", ("Due Dates",),
                                        ("About Dates", "Changelog", "Short"))]


def test_cross_note_pairs_are_unlinked_and_share_a_folder(pools):
    assert pools["folder/two_notes"].pool == [
        draw.Candidate("folder/two_notes", ("Filters", "Scheduled Dates"))]
    assert len(pools["note/fact"].pool) == 4


def test_the_seeded_order_and_the_rule_that_no_source_note_serves_twice():
    toy = {"note/fact": draw.Pool(4, {}, [fact(n) for n in "dcab"]),
           "link/hop": draw.Pool(3, {}, [hop("n", "y"), hop("c", "z"), hop("m", "x")])}
    state = draw.draw(toy, PLAN, 20261209)
    # default_rng(20261209).permutation(4) is [3, 2, 1, 0]; the next permutation(3)
    # on the same generator is [2, 0, 1].
    assert [c["notes"] for c in state["orders"]["note/fact"]] == [["d"], ["c"], ["b"], ["a"]]
    assert [c["notes"] for c in state["orders"]["link/hop"]] == [
        ["n", "y"], ["c", "z"], ["m", "x"]]
    slots = state["slots"]
    assert [s["notes"] for s in slots] == [["d"], ["c"], ["n", "y"], ["m", "x"]]
    assert [s["writer"] for s in slots] == [0, 1, 2, 0]
    assert [(s["candidate"], s["skipped_before"]) for s in slots] == [
        (0, 0), (1, 0), (0, 0), (2, 1)]
    assert state["skips"] == [{"subtype": "link/hop", "candidate": 1, "notes": ["c", "z"],
                               "reason": "source used"}]
    state, slot = draw.next_candidate(state, "note/fact", replaces=1)
    assert slot is not None
    assert (slot["slot"], slot["notes"], slot["writer"], slot["replaces"]) == (4, ["b"], 1, 1)
    state, slot = draw.next_candidate(state, "note/fact", replaces=4)
    assert slot is not None and slot["notes"] == ["a"]
    state, slot = draw.next_candidate(state, "note/fact", replaces=5)
    assert slot is None
    assert len(state["slots"]) == 6


def test_a_type_stops_when_its_pool_runs_out():
    toy = {"note/fact": draw.Pool(1, {}, [fact("a")]), "link/hop": draw.Pool(0, {}, [])}
    state = draw.draw(toy, PLAN, 20261209)
    assert [s["notes"] for s in state["slots"]] == [["a"]]
    assert state["shortfall"] == {"note/fact": 1, "link/hop": 2}


def hand_state(discarded):
    """Slot 0 used a and b; the next link candidate, a and c, shares a with it."""
    order = [{"notes": ["a", "b"], "linkers": []}, {"notes": ["a", "c"], "linkers": []}]
    slot0 = {"slot": 0, "type": "multi-hop", "subtype": "link/hop", "family": "multi-hop",
             "notes": ["a", "b"], "linkers": [], "candidate": 0, "skipped_before": 0,
             "writer": 0, "replaces": None}
    return {"seed": 1, "orders": {"link/hop": order}, "next": {"link/hop": 1},
            "slots": [slot0], "skips": [], "shortfall": {}, "discarded": discarded,
            "plan": {"link/hop": {"type": "multi-hop", "n": 1, "family": "multi-hop"}}}


def test_the_notes_of_a_discarded_slot_may_be_drawn_again():
    # Only a live (waiting or kept) slot holds its notes: the design skips a candidate
    # whose note is the source of an accepted slot, not of a discarded one.
    state, slot = draw.next_candidate(hand_state([]), "link/hop", replaces=0)
    assert slot is None
    assert state["skips"] == [{"subtype": "link/hop", "candidate": 1, "notes": ["a", "c"],
                               "reason": "source used"}]
    state, slot = draw.next_candidate(hand_state([0]), "link/hop", replaces=0)
    assert slot is not None
    assert (slot["slot"], slot["notes"], slot["replaces"]) == (1, ["a", "c"], 0)
    assert draw.used_notes(state) == ["a", "c"]

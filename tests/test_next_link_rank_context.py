"""The sentence that holds a link, the notes a pool note was reached from, and the
prefix the reranker sees (lrr.next.link_rank.context)."""

from next_link_rank_toy import hub_vault, note
from toy import make_bench

from lrr.next.link_rank import context

WORDS = [f"w{i}" for i in range(60)]
WINDOW = " ".join(WORDS[10:50])


def capped_line(link: str) -> str:
    return " ".join([*WORDS[:30], link, *WORDS[31:]]) + "."


def test_a_body_sentence_is_cut_at_its_full_stop(tmp_path):
    vault = make_bench(tmp_path).index.vault
    assert vault is not None
    assert context.link_sentence(vault.notes["Alpha"], "Gamma") == (
        "Alpha depends on [[Gamma]].", "body", False)


def test_a_link_only_in_the_frontmatter_gives_its_whole_line(tmp_path):
    vault = make_bench(tmp_path).index.vault
    assert vault is not None
    assert context.link_sentence(vault.notes["Alpha"], "Delta") == (
        "lead: '[[Delta]]'", "frontmatter", False)


def test_the_body_is_preferred_over_the_frontmatter():
    text = "---\nlead: '[[X]]'\n---\n\nWe met [[X]] today. Later more."
    assert context.link_sentence(note(text), "X") == ("We met [[X]] today.", "body", False)


def test_one_sentence_of_several_on_a_line_and_an_aliased_link():
    text = "Sat in on [[M]]. Spent a while rereading [[INC-1|the fire drill]]. Caught up."
    assert context.link_sentence(note(text), "INC-1") == (
        "Spent a while rereading [[INC-1|the fire drill]].", "body", False)


def test_a_full_stop_inside_a_link_does_not_end_the_sentence():
    assert context.link_sentence(note("[[Dr. Who]] came. Then left."), "Dr. Who") == (
        "[[Dr. Who]] came.", "body", False)


def test_a_list_line_is_taken_whole():
    line = "- [[Odette]] to refresh the runbook by 18 March 2022."
    assert context.link_sentence(note(f"Actions:\n{line}\nDone."), "Odette") == (
        line, "line", False)


def test_a_note_without_the_link_has_no_sentence(tmp_path):
    vault = make_bench(tmp_path).index.vault
    assert vault is not None
    assert context.link_sentence(vault.notes["Alpha"], "Nobody") is None


def test_masking_keeps_the_length_and_hides_the_link():
    assert context.mask_links("a [[B. c]] d.") == "a XXXXXXXX d."


def test_a_long_sentence_keeps_forty_words_around_the_link():
    assert context.link_sentence(note(capped_line("[[T]]")), "T") == (
        f"... {WINDOW.replace('w30', '[[T]]')} ...", "body", True)


def test_the_cap_never_cuts_a_link():
    link = "[[2022-12-31 Safilt sync|the awkward one]]"
    assert context.link_sentence(note(capped_line(link)), "2022-12-31 Safilt sync") == (
        f"... {WINDOW.replace('w30', link)} ...", "body", True)


def test_sources_follow_the_seed_that_links_the_note(tmp_path):
    vault = make_bench(tmp_path).index.vault
    assert vault is not None
    assert context.link_sources(vault, "Gamma", ["Alpha"]) == [
        ("Alpha", "out", "Alpha depends on [[Gamma]].")]
    assert context.link_sources(vault, "Delta", ["Alpha"]) == [
        ("Alpha", "out", "lead: '[[Delta]]'")]


def test_a_note_that_links_its_seed_is_its_own_source(tmp_path):
    vault = make_bench(tmp_path).index.vault
    assert vault is not None
    assert context.link_sources(vault, "Alpha", ["Delta"]) == [
        ("Delta", "out", "Delta wrote about [[Alpha]].")]
    assert context.link_sources(vault, "Alpha", ["Gamma"]) == [
        ("Alpha", "back", "Alpha depends on [[Gamma]].")]
    assert context.link_sources(vault, "Alpha", ["Beta"]) == []


def test_the_prefix_names_each_source_before_its_sentence():
    sources = [("Alpha", "out", "Alpha depends on [[Gamma]].")]
    assert context.prefix(sources) == "[Alpha] Alpha depends on [[Gamma]]."
    assert context.prefix(sources, title_only=True) == "[Alpha]"
    assert context.prefix([("Alpha", "out", None)]) == "[Alpha]"


def test_a_third_source_is_dropped(tmp_path):
    vault = hub_vault(tmp_path)
    sources = context.link_sources(vault, "Hub", ["S1", "S2", "S3"])
    assert sources == [("S1", "out", "S1 cites [[Hub]]."), ("S2", "out", "S2 cites [[Hub]].")]
    assert context.prefix(sources) == "[S1] S1 cites [[Hub]]. [S2] S2 cites [[Hub]]."


def test_the_reranker_texts_prefix_only_the_notes_given(tmp_path):
    index = make_bench(tmp_path).index
    texts = context.reranker_texts(index, (0, 2), {"Gamma": "[Alpha] x."})
    assert texts == [index.chunks[0].text, "[Alpha] x.\n\n" + index.chunks[2].text]


def test_note_prefixes_record_sources_caps_and_missing_sentences(tmp_path):
    vault = hub_vault(tmp_path)
    found = context.note_prefixes(vault, ["S1", "Hub"], ["S1"])
    assert found.prefixes == {"Hub": "[S1] S1 cites [[Hub]]."}
    assert found.sources == {"Hub": [["S1", "out"]]}
    assert found.capped == []
    assert found.no_sentence == []

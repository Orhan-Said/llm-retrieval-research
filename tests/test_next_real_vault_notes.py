"""The real-vault parser: which files are notes, how code hides links, and how a link
in a person's vault resolves (case, paths, aliases, escaped table pipes, embeds)."""

import subprocess

import pytest
from next_real_vault_toy import FILES, write_folder

from lrr.next.real_vault import notes


@pytest.fixture
def toy(tmp_path):
    return notes.load_real_vault(write_folder(tmp_path))


def test_notes_and_what_was_left_out(toy):
    assert list(toy.docs) == ["A", "B", "C"]
    assert toy.left_out == [("README", "publish: false"),
                            ("_meta/templates/T", "excluded folder _meta")]
    assert toy.docs["B"] == FILES["B.md"]
    assert toy.vault.notes["C"].path == "Sub/C.md"


def test_links_backlinks_and_display_text(toy):
    links = {title: note.links for title, note in toy.vault.notes.items()}
    assert links == {"A": ["B", "C"], "B": ["A"], "C": []}
    assert toy.vault.backlinks == {"B": ["A"], "C": ["A"], "A": ["B"]}
    assert toy.vault.notes["A"].aliases == {"the second": "B", "c part": "C", "bee": "B"}


def test_every_link_occurrence_lands_in_exactly_one_class(toy):
    counts = toy.link_counts
    exclusive = {key: counts[key] for key in notes.EXCLUSIVE}
    assert exclusive == {"by_name": 4, "self": 1, "by_alias": 1, "file_embed": 1,
                         "same_note_heading": 1, "unresolved": 0, "ambiguous": 0}
    assert counts["occurrences"] == 8
    assert counts["note_embeds"] == 1
    assert counts["display_occurrences"] == 3
    assert counts["self_heading"] == 1


def test_two_notes_whose_names_differ_only_in_case_are_refused(tmp_path):
    write_folder(tmp_path, {"X.md": "one", "sub/x.md": "two"})
    with pytest.raises(ValueError, match="two notes share the name 'x'"):
        notes.load_real_vault(tmp_path)


def test_a_fence_inside_a_callout_hides_its_links_until_it_closes():
    text = "> [!note]\n> ````\n> [[Ghost]]\n> ````\n> after [[B]]\n"
    blanked = notes.blank_code(text)
    assert len(blanked) == len(text)
    assert blanked.count("\n") == text.count("\n")
    assert [link.page for link in notes.find_links(blanked)] == ["B"]


def test_an_indented_tilde_fence_and_an_unclosed_fence_are_code():
    text = "  ~~~js\n[[Ghost]]\n  ~~~\n[[B]]\n```\n[[Ghost4]]\n"
    assert [link.page for link in notes.find_links(notes.blank_code(text))] == ["B"]


def test_code_in_a_links_heading_does_not_break_the_link():
    text = "Read [[B#`code`|shown]] now."
    (link,) = notes.find_links(notes.blank_code(text))
    assert (link.page, link.display, link.embed, link.start) == ("B", "shown", False, 5)
    assert text[link.start:link.end] == "[[B#`code`|shown]]"


def test_drop_fences_empties_fenced_lines_and_keeps_inline_code():
    text = "a `x`\n```\ncode\n```\nb\n"
    assert notes.drop_fences(text) == "a `x`\n\n\n\nb\n"


def test_resolver_order_path_then_stem_then_alias_and_ambiguous_aliases():
    resolve = notes.make_resolver({"A": "Sub/A", "B": "B", "C": "C"},
                                  {"A": {}, "B": {"aliases": ["Same"]},
                                   "C": {"aliases": ["same", "Old/C"]}})
    assert resolve("sub/a") == ("A", "path")
    assert resolve("a") == ("A", "stem")
    assert resolve("old/c") == ("C", "alias")
    assert resolve("same") == (None, "ambiguous")
    assert resolve("nowhere") == (None, "unresolved")


def test_notes_sha_names_the_text_of_every_note(toy):
    first = notes.notes_sha(toy.docs)
    assert first == notes.notes_sha(dict(reversed(list(toy.docs.items()))))
    assert first != notes.notes_sha({**toy.docs, "C": "changed"})


def test_the_checkout_must_sit_at_the_pinned_commit(tmp_path):
    with pytest.raises(SystemExit, match="absent"):
        notes.check_checkout(tmp_path / "none", "abc")
    git = ["git", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    write_folder(tmp_path / "docs", {"A.md": "a"})
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"],
                   check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    assert notes.check_checkout(tmp_path, head) == head
    with pytest.raises(SystemExit, match="not the pinned"):
        notes.check_checkout(tmp_path, "0" * 40)
    (tmp_path / "docs" / "A.md").write_text("edited")
    with pytest.raises(SystemExit, match="changed"):
        notes.check_checkout(tmp_path, head)

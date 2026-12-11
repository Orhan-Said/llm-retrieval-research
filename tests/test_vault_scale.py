"""What grows when the vault grows: the report's reading of the scale results rests on it.

The three sizes are nested, and the notes a larger size adds are about other projects.
So a project named in a question is mentioned by the same notes at every size, and so
by a smaller share of them, while the words every incident note uses keep their share.
These tests read the generated vaults and are skipped until the vaults are on disk.
"""

import re
from fractions import Fraction

import pytest

from lrr.corpus import ROOT, load_documents, load_questions

SIZES = ("vault-S", "vault-L", "vault-XL")
pytestmark = pytest.mark.skipif(
    not all((ROOT / "data" / "vault" / size.removeprefix("vault-")).is_dir() for size in SIZES),
    reason="needs the three generated vaults (python -m lrr.vault.build)")


@pytest.fixture(scope="module")
def vaults() -> dict[str, dict[str, str]]:
    return {size: {name: text.lower() for name, text in load_documents(size).items()}
            for size in SIZES}


def mentions(notes: dict[str, str], word: str) -> set[str]:
    found = re.compile(rf"\b{re.escape(word.lower())}\b")
    return {name for name, text in notes.items() if found.search(text)}


def opaque_projects() -> list[str]:
    """The project each opaque-id question names, without the word Project."""
    questions = [q for q in load_questions("vault-S")
                 if q["type"] == "link-following" and q["subtype"].startswith("opaque")]
    return sorted({group[0].removeprefix("Project ") for q in questions
                   for group in q["evidence"] if group[0].startswith("Project ")})


def test_every_note_of_a_smaller_vault_is_in_the_larger_ones(vaults):
    small, large, largest = (set(vaults[size]) for size in SIZES)
    assert small < large < largest
    assert all(vaults["vault-XL"][name] == vaults["vault-S"][name] for name in small)


def test_the_opaque_id_questions_name_projects_of_the_small_vault():
    projects = opaque_projects()
    assert len(projects) >= 10      # 13 questions; a project may be asked about twice


def test_no_note_a_larger_vault_adds_mentions_a_project_the_questions_name(vaults):
    for project in opaque_projects():
        small = mentions(vaults["vault-S"], project)
        assert small, project
        for size in ("vault-L", "vault-XL"):
            assert mentions(vaults[size], project) == small, (project, size)


def incident_words(notes: dict[str, str]) -> set[str]:
    """The words that every incident note of a vault uses."""
    incidents = [text for name, text in notes.items() if re.fullmatch(r"INC-\d+", name)]
    assert incidents
    return set.intersection(*(set(re.findall(r"\b\w+\b", text)) for text in incidents))


def shares(vaults: dict[str, dict[str, str]], word: str) -> list[Fraction]:
    return [Fraction(len(mentions(vaults[size], word)), len(vaults[size])) for size in SIZES]


def test_the_words_every_incident_note_uses_keep_their_share_as_the_vault_grows(vaults):
    """The report says that for each such word the largest share of notes that use it
    across the three sizes is less than 1.1 times the smallest, and that severity, root
    and cause keep exactly the same share."""
    words = incident_words(vaults["vault-S"])
    assert {"severity", "root", "cause"} <= words
    for word in words:
        found = shares(vaults, word)
        assert min(found) > 0, word
        assert max(found) / min(found) < Fraction(11, 10), (word, [float(s) for s in found])
    for word in ("severity", "root", "cause"):
        assert len(set(shares(vaults, word))) == 1, word


def test_an_opaque_id_question_has_one_incident_of_its_severity_among_the_project_s_links(vaults):
    notes = vaults["vault-S"]                       # lower-cased text, original note names
    questions = [q for q in load_questions("vault-S")
                 if q["type"] == "link-following" and q["subtype"].startswith("opaque")]
    assert len(questions) == 13
    for q in questions:
        (project,), (incident,) = q["evidence"]
        asked = re.search(r"SEV\d", q["question"])
        assert asked, q["question"]
        linked = {name.upper() for name in re.findall(r"\[\[(inc-\d+)\]\]", notes[project])}
        severity = re.compile(rf"^severity: {asked.group(0).lower()}$", re.MULTILINE)
        same = {name for name in linked if severity.search(notes[name])}
        assert same == {incident}, (q["id"], sorted(linked), sorted(same))

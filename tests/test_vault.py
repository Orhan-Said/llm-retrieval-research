"""The vault and its questions must be deterministic and internally consistent."""

import json
import re
from dataclasses import asdict

import pytest

from lrr.vault.build import ROOT, make, write
from lrr.vault.chains import distinctive_words, later_hop_names_start
from lrr.vault.notes import Registry, euros, long_date
from lrr.vault.parse import load_vault, parse_note
from lrr.vault.questions import build_questions


def _match(pattern: str, text: str) -> re.Match[str]:
    found = re.search(pattern, text)
    assert found is not None, text
    return found


@pytest.fixture(scope="module")
def small():
    return make("S")


@pytest.fixture(scope="module")
def questions():
    return build_questions()


def test_same_seed_gives_identical_vault(tmp_path):
    first = write("S", tmp_path / "a")
    second = write("S", tmp_path / "b")
    assert first["sha256"] == second["sha256"]
    assert first["notes"] == 395


def test_generator_reproduces_the_committed_small_vault(tmp_path):
    """The committed vault-S is what the questions' evidence names; L and XL are rebuilt."""
    manifest = write("S", tmp_path / "S")
    assert manifest["sha256"] == (
        "d6bc4b679c13042fc62f26337d01b133fe02a1b55f39c6c04a6edf004c18fd92")
    committed = json.loads((ROOT / "data" / "vault" / "S" / "MANIFEST.json").read_text())
    assert committed["sha256"] == manifest["sha256"]


def test_generator_reproduces_the_committed_question_file(questions):
    committed = (ROOT / "data" / "questions" / "vault.jsonl").read_text(encoding="utf-8")
    built = "".join(json.dumps(asdict(q), ensure_ascii=False) + "\n" for q in questions)
    assert built == committed


def test_small_vault_is_a_subset_of_the_large_one(small):
    large = {n.title: n.text() for n in make("L")[1]}
    assert len(large) == 40 * 79
    for note in small[1]:
        assert large[note.title] == note.text()


def test_distractor_divisions_never_link_into_the_small_vault(tmp_path):
    write("L", tmp_path / "L")
    vault = load_vault(tmp_path / "L")
    small_titles = {n.title for n in make("S")[1]}
    for note in vault.notes.values():
        if note.title not in small_titles:
            assert not small_titles.intersection(note.links), note.title


def test_question_counts(questions):
    counts = {}
    for q in questions:
        counts[q.type] = counts.get(q.type, 0) + 1
    assert counts == {"factoid": 40, "multi-hop": 40, "cross-note": 40,
                      "link-following": 40, "unanswerable": 20}
    assert len({q.id for q in questions}) == 180
    assert len({q.question for q in questions}) == 180


def test_questions_are_stable_across_builds(questions):
    again = build_questions()
    assert json.dumps([asdict(q) for q in questions]) == json.dumps([asdict(q) for q in again])


def _forms(answer: str) -> list[str]:
    """Ways an answer may be written in a note."""
    forms = [answer]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", answer):
        import datetime as dt
        forms.append(long_date(dt.date.fromisoformat(answer)))
    if re.fullmatch(r"\d+", answer):
        forms.append(euros(int(answer)))
    return forms


def test_evidence_notes_exist_and_state_the_answer(small, questions):
    text = {n.title: n.text() for n in small[1]}
    for q in questions:
        for group in q.evidence:
            assert group and all(title in text for title in group), q.id
        if q.type in {"factoid", "multi-hop"} or q.subtype.startswith(("opaque", "alias")):
            for title in q.evidence[-1]:
                body = text[title].lower()
                assert any(f.lower() in body for f in _forms(q.answer[0])), (q.id, title)


def test_multi_hop_evidence_groups_do_not_overlap(questions):
    for q in questions:
        if q.type == "multi-hop":
            assert len(q.evidence) in (2, 3)
            seen = set()
            for group in q.evidence:
                assert not seen.intersection(group), q.id
                seen.update(group)


def test_multi_hop_split_is_24_two_hop_and_16_three_hop(questions):
    hops = [len(q.evidence) for q in questions if q.type == "multi-hop"]
    assert (hops.count(2), hops.count(3)) == (24, 16)


def test_later_hops_never_name_the_start_entity(small, questions):
    """Otherwise a keyword search for the start entity finds the later hop without a link."""
    text = {n.title: n.text() for n in small[1]}
    leaks = [q.id for q in questions if q.type == "multi-hop"
             for group in q.evidence[1:] for title in group if q.path[0] in text[title]]
    assert leaks == []


def test_later_hop_names_start_reads_every_later_evidence_note():
    registry = Registry()
    registry.add("Ada Lin", "team", "Team Oro", "Ada Lin")
    registry.add("Team Oro", "lead", "Bo Kim", "Team Oro")
    steps: list[tuple[str, str, object]] = [("Ada Lin", "team", "Team Oro"),
                                            ("Team Oro", "lead", "Bo Kim")]
    quiet = {"Ada Lin": "# Ada Lin\n\nOn [[Team Oro]].", "Team Oro": "# Team Oro\n\nLed by Bo."}
    assert later_hop_names_start(registry, quiet, steps) is False
    linked = {**quiet, "Team Oro": "# Team Oro\n\nMembers: [[Ada Lin]]."}
    assert later_hop_names_start(registry, linked, steps) is True
    plain = {**quiet, "Team Oro": "# Team Oro\n\nAda Lin joined in May."}
    assert later_hop_names_start(registry, plain, steps) is True


def test_later_hop_names_start_reads_the_third_hop():
    registry = Registry()
    registry.add("Ada Lin", "team", "Team Oro", "Ada Lin")
    registry.add("Team Oro", "lead", "Bo Kim", "Team Oro")
    registry.add("Bo Kim", "office", "Vexa Office", "Bo Kim")
    steps: list[tuple[str, str, object]] = [("Ada Lin", "team", "Team Oro"),
                                            ("Team Oro", "lead", "Bo Kim"),
                                            ("Bo Kim", "office", "Vexa Office")]
    texts = {"Ada Lin": "# Ada Lin\n\nOn [[Team Oro]].", "Team Oro": "# Team Oro\n\nLed by Bo.",
             "Bo Kim": "# Bo Kim\n\nSits next to Ada Lin."}
    assert later_hop_names_start(registry, texts, steps) is True


def test_later_hop_names_start_reads_every_note_of_an_evidence_group():
    registry = Registry()
    registry.add("Ada Lin", "team", "Team Oro", "Ada Lin")
    registry.add("Team Oro", "lead", "Bo Kim", "Team Oro")
    registry.add("Team Oro", "lead", "Bo Kim", "Oro charter")
    steps: list[tuple[str, str, object]] = [("Ada Lin", "team", "Team Oro"),
                                            ("Team Oro", "lead", "Bo Kim")]
    texts = {"Ada Lin": "# Ada Lin\n\nOn [[Team Oro]].", "Team Oro": "# Team Oro\n\nLed by Bo.",
             "Oro charter": "# Oro charter\n\nAda Lin wrote it."}
    assert registry.get("Team Oro", "lead").notes == ["Team Oro", "Oro charter"]
    assert later_hop_names_start(registry, texts, steps) is True


def test_distinctive_words_are_the_made_up_words_of_a_name():
    assert distinctive_words("2024-03-24 Giapu sync") == ("Giapu",)
    assert distinctive_words("Project Giapu") == ("Giapu",)
    assert distinctive_words("Grifeil Office") == ("Grifeil",)
    assert distinctive_words("Sigrid Ziegler") == ()
    assert distinctive_words("INC-1003") == ()


def test_later_hop_sharing_the_start_entitys_made_up_word_names_it():
    """A meeting named after its project: a search for the project word finds hop 2."""
    registry = Registry()
    registry.add("2024-03-24 Giapu sync", "project", "Project Giapu", "2024-03-24 Giapu sync")
    registry.add("Project Giapu", "target", "2022-12-22", "Project Giapu")
    steps: list[tuple[str, str, object]] = [
        ("2024-03-24 Giapu sync", "project", "Project Giapu"),
        ("Project Giapu", "target", "2022-12-22")]
    texts = {"2024-03-24 Giapu sync": "# 2024-03-24 Giapu sync\n\nAbout [[Project Giapu]].",
             "Project Giapu": "# Project Giapu\n\nTarget 2022-12-22."}
    assert later_hop_names_start(registry, texts, steps) is True
    other = {**texts, "Project Giapu": "# Project Vexa\n\nTarget 2022-12-22, Giapuno."}
    assert later_hop_names_start(registry, other, steps) is False


def test_shared_first_or_last_names_do_not_count_as_naming_the_start():
    registry = Registry()
    registry.add("Ada Lin", "team", "Team Oro", "Ada Lin")
    registry.add("Team Oro", "lead", "Bo Kim", "Team Oro")
    steps: list[tuple[str, str, object]] = [("Ada Lin", "team", "Team Oro"),
                                            ("Team Oro", "lead", "Bo Kim")]
    texts = {"Ada Lin": "# Ada Lin\n\nOn [[Team Oro]].",
             "Team Oro": "# Team Oro\n\nLed by Bo; Mei Lin and Ada Ruiz are members."}
    assert later_hop_names_start(registry, texts, steps) is False


def test_later_hops_never_share_a_made_up_word_with_the_start_entity(small, questions):
    """M2-005 once asked about the 'Giapu sync' meeting with 'Project Giapu' as hop 2."""
    text = {n.title: n.text() for n in small[1]}
    leaks = [q.id for q in questions if q.type == "multi-hop"
             for group in q.evidence[1:] for title in group
             for word in distinctive_words(q.path[0])
             if re.search(rf"\b{word}\b", text[title])]
    assert leaks == []


def _supplier_reachable(division, key):
    components = {c.key: c for c in division.components}
    stack, seen = [key], set()
    while stack:
        component = components[stack.pop()]
        if component.key in seen:
            continue
        seen.add(component.key)
        if component.vendor:
            return True
        stack.extend(component.depends_on)
    return False


def test_no_vendor_questions_reach_no_supplier_through_their_dependencies(small, questions):
    divisions = {d.index: d for d in small[0]}
    asked = [(q.id, _match(r"does (\S+) rely on", q.question).group(1), q.division)
             for q in questions if q.subtype == "no_vendor"]
    assert len(asked) == 5
    reachable = [qid for qid, key, div in asked if _supplier_reachable(divisions[div], key)]
    assert reachable == []


def test_opaque_targets_never_name_the_linking_note(small, questions):
    text = {n.title: n.text() for n in small[1]}
    for q in questions:
        if q.subtype.startswith(("opaque", "alias")):
            anchor, target = q.evidence[0][0], q.evidence[1][0]
            assert anchor not in text[target], q.id
            assert target in text[anchor], q.id


def test_alias_text_never_appears_in_the_target_note(small, questions):
    text = {n.title: n.text() for n in small[1]}
    for q in questions:
        if q.subtype.startswith("alias"):
            alias = _match(r'"([^"]+)"', q.question).group(1)
            assert alias not in text[q.evidence[1][0]], q.id


def test_alias_questions_name_the_journal_entry_by_author_and_date(questions):
    """Nicknames recur across divisions; the author and date pick out one journal entry."""
    aliased = [q for q in questions if q.subtype.startswith("alias")]
    assert len(aliased) == 13
    for q in aliased:
        author, date = _match(r"journal entry of (.+) for (\d{4}-\d{2}-\d{2}) calls",
                              q.question).groups()
        assert q.evidence[0] == [f"Log {date} ({author})"], q.id


def test_backlink_evidence_notes_name_the_target_the_question_asks_about(small, questions):
    """Why keyword search can answer backlink questions: every answer note links the target."""
    text = {n.title: n.text() for n in small[1]}
    backlink = [q for q in questions if q.subtype.startswith("backlink")]
    assert len(backlink) == 14
    for q in backlink:
        anchor = max((t for t in text if t in q.question), key=len)
        assert all(f"[[{anchor}" in text[t] for group in q.evidence for t in group), q.id


WANTED = {"meetings_citing_decision": "meeting", "superseded_by": "decision",
          "mentees": "person", "projects_touching_component": "project",
          "callers": "component", "components_on_vendor": "component",
          "journal_mentions": "log"}


def _unrelated(vault, anchor, subtype):
    """Notes that link to the anchor but are not the kind the question asks for."""
    kind = WANTED[subtype.split("/")[1]]
    return {b for b in vault.backlinks.get(anchor, []) if vault.notes[b].type != kind}


def test_backlink_answers_match_the_parsed_link_graph(tmp_path, questions):
    write("S", tmp_path / "S")
    vault = load_vault(tmp_path / "S")
    for q in questions:
        if q.subtype.startswith("backlink"):
            named = [t for t in vault.notes if t in q.question]
            anchor = max(named, key=len)
            linking = set(vault.backlinks.get(anchor, []))
            assert set(q.answer) == linking - _unrelated(vault, anchor, q.subtype), q.id


def test_every_link_in_the_small_vault_points_at_a_note(tmp_path):
    """The report says the link graph is clean. load_vault drops a link whose target
    is missing, so this reads the links before that filter."""
    root = tmp_path / "S"
    write("S", root)
    parsed = [parse_note(path, root) for path in sorted(root.rglob("*.md"))]
    titles = {note.title for note in parsed}
    links = [(note.title, target) for note in parsed for target in note.links]
    assert (len(parsed), len(links)) == (395, 1558)
    assert [link for link in links if link[1] not in titles] == []


def test_unanswerable_entities_do_not_exist(questions):
    titles = {n.title for n in make("XL")[1]}
    ghosts = [q for q in questions if q.subtype == "no_such_entity"]
    assert len(ghosts) == 5
    for q in ghosts:
        assert _match(r"Project \w+", q.question).group(0) not in titles

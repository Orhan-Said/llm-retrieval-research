"""The proof that a variant changes no answer or evidence, and that it catches what it
should (lrr.next.same_subject.proof, proof_text, proof_links)."""

import shutil

import pytest

from lrr.corpus import ROOT
from lrr.next.same_subject import build, plan, proof
from lrr.next.same_subject.proof_links import backlink_answer, backlink_questions
from lrr.next.same_subject.settings import BY_LABEL
from lrr.vault.parse import load_vault

L_ROOT = ROOT / "data" / "vault" / "L"


@pytest.fixture(scope="module")
def df():
    return plan.project_df(build.S_ROOT)


@pytest.fixture(scope="module")
def built(tmp_path_factory, df):
    root = tmp_path_factory.mktemp("trial")
    out = {}
    for label in ("vault-mention-text-T", "vault-mention-link-T", "vault-same-text-T"):
        plan_, _, _ = build.ensure(BY_LABEL[label], root, df)
        out[label] = (plan_, build.vault_dir(label, root))
    return out


def copy(built, label, tmp_path):
    plan_, folder = built[label]
    target = tmp_path / folder.name
    shutil.copytree(folder, target)
    return plan_, target


def failed(rows, check):
    (found,) = [r for r in rows if r["check"] == check]
    return found


def test_backlink_answers_hold_on_vault_s():
    small = load_vault(build.S_ROOT)
    asked = backlink_questions()
    assert len(asked) == 14
    titles = set(small.notes)
    assert all(backlink_answer(small, q, titles) == set(q["answer"]) for q in asked)


@pytest.mark.skipif(not L_ROOT.exists(), reason="data/vault/L not generated")
def test_every_check_passes_on_vault_mention_text_l(tmp_path, df):
    variant = BY_LABEL["vault-mention-text-L"]
    plan_, _, _ = build.ensure(variant, tmp_path, df)
    rows = proof.prove(plan_, build.vault_dir(variant.label, tmp_path), L_ROOT)
    assert [r["check"] for r in rows] == [
        "s_notes_identical", "distractors_restored", "one_mention", "carrier_rule", "no_leak",
        "links_unchanged", "backlink_answers", "questions_unchanged", "titles_unique",
        "df_as_planned"]
    assert all(r["passed"] for r in rows)
    assert failed(rows, "questions_unchanged")["checked"] == 27 + 215
    assert failed(rows, "one_mention")["checked"] == 2765


def test_every_check_passes_on_the_trial_asides(built):
    plan_, folder = built["vault-same-text-T"]
    rows = proof.prove(plan_, folder, None)
    assert [r["check"] for r in rows][:2] == ["s_notes_identical", "asides_closed"]
    assert len(rows) == 10
    assert all(r["passed"] for r in rows)
    assert failed(rows, "titles_unique")["checked"] == 158


def test_a_person_named_in_an_aside_breaks_the_carrier_rule(built, tmp_path):
    plan_, folder = copy(built, "vault-same-text-T", tmp_path)
    path = folder / "asides" / "Aside 00001.md"
    path.write_text(path.read_text().replace("\n\n", "\n\nKofi Delacroix ", 1))
    row = failed(proof.prove(plan_, folder, None), "carrier_rule")
    assert not row["passed"]
    assert row["failed"] == 1


def test_an_incident_carrier_breaks_the_carrier_rule(built, tmp_path):
    plan_, folder = copy(built, "vault-mention-text-T", tmp_path)
    incident = next(n for n in build.source_notes("T")
                    if n.division >= 5 and n.type == "incident")
    path = folder / incident.path
    path.write_text(path.read_text().replace(
        f"# {incident.title}\n\n", f"# {incident.title}\n\nJotted Project Vluho on a sticky "
        "note.\n\n", 1))
    row = failed(proof.prove(plan_, folder, None), "carrier_rule")
    assert row["failed"] == 1
    assert incident.path in row["detail"]


def test_a_link_to_another_note_breaks_the_links(built, tmp_path):
    plan_, folder = copy(built, "vault-mention-link-T", tmp_path)
    title, project = next(iter(sorted(plan_.mentions.items())))
    path = next(folder.rglob(f"{title}.md"))
    path.write_text(path.read_text().replace(f"[[{project}]]", "[[lidir-broker]]", 1))
    row = failed(proof.prove(plan_, folder, None), "links_unchanged")
    assert not row["passed"]
    assert "lidir-broker backlinks" in row["detail"]


def test_a_question_word_in_added_text_leaks(built, tmp_path):
    plan_, folder = copy(built, "vault-same-text-T", tmp_path)
    path = folder / "asides" / "Aside 00002.md"
    path.write_text(path.read_text().rstrip("\n") + " Thinking about lunch.\n")
    row = failed(proof.prove(plan_, folder, None), "no_leak")
    assert not row["passed"]
    assert "'about'" in row["detail"]


def test_a_ghost_project_leaks(built, tmp_path):
    plan_, folder = copy(built, "vault-mention-text-T", tmp_path)
    title, project = next(iter(sorted(plan_.mentions.items())))
    path = next(folder.rglob(f"{title}.md"))
    path.write_text(path.read_text().replace(project, "Project Hedrial", 1))
    row = failed(proof.prove(plan_, folder, None), "no_leak")
    assert row["failed"] == 1
    assert "ghost 'Hedrial'" in row["detail"]


def test_one_changed_byte_in_a_vault_s_note_is_caught(built, tmp_path):
    plan_, folder = copy(built, "vault-mention-text-T", tmp_path)
    path = folder / "people" / "Kofi Delacroix.md"
    text = path.read_text()
    path.write_text(text[:-2] + ("x" if text[-2] != "x" else "y") + text[-1])
    rows = proof.prove(plan_, folder, None)
    assert failed(rows, "s_notes_identical")["detail"] == "people/Kofi Delacroix.md"

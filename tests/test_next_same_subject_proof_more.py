"""Each proof check that the first test file only sees passing, made to fail by one
change to a copied trial vault (lrr.next.same_subject.proof, proof_text, proof_links).
A check that always passed would fail these tests."""

import re
import shutil

import pytest

from lrr.next.same_subject import build, plan, proof, proof_text
from lrr.next.same_subject.settings import BY_LABEL, S_DIVISIONS

TEXT_T, SAME_T = "vault-mention-text-T", "vault-same-text-T"


@pytest.fixture(scope="module")
def df():
    return plan.project_df(build.S_ROOT)


@pytest.fixture(scope="module")
def built(tmp_path_factory, df):
    root = tmp_path_factory.mktemp("trial")
    out = {}
    for label in (TEXT_T, SAME_T):
        plan_, _, _ = build.ensure(BY_LABEL[label], root, df)
        out[label] = (plan_, build.vault_dir(label, root))
    return out


def copy(built, label, tmp_path):
    plan_, folder = built[label]
    target = tmp_path / folder.name
    shutil.copytree(folder, target)
    return plan_, target


def check(rows, name):
    (found,) = [r for r in rows if r["check"] == name]
    return found


def plain_distractors(plan_, kind=None):
    """Notes of the trial's two other divisions that carry no mention."""
    return [n for n in build.source_notes("T") if n.division >= S_DIVISIONS
            and n.title not in plan_.mentions and (kind is None or n.type == kind)]


def test_a_second_mention_breaks_one_mention_and_the_planned_df(built, tmp_path):
    plan_, folder = copy(built, TEXT_T, tmp_path)
    note = plain_distractors(plan_)[0]
    path = folder / note.path
    path.write_text(path.read_text() + "\nJotted Project Vluho on a sticky note.\n")
    rows = proof.prove(plan_, folder, None)
    one = check(rows, "one_mention")
    assert (one["passed"], one["failed"], one["detail"]) == (False, 1, note.path)
    df_row = check(rows, "df_as_planned")
    assert df_row["failed"] == 1
    assert df_row["detail"].startswith("Project Vluho df ")
    # The paragraph is not right after the title, so stripping cannot remove it either.
    assert check(rows, "distractors_restored")["detail"] == note.path


def test_one_changed_byte_in_a_distractor_is_caught(built, tmp_path):
    plan_, folder = copy(built, TEXT_T, tmp_path)
    note = plain_distractors(plan_)[1]
    path = folder / note.path
    text = path.read_text()
    path.write_text(text[:-2] + ("x" if text[-2] != "x" else "y") + text[-1])
    row = check(proof.prove(plan_, folder, None), "distractors_restored")
    assert (row["passed"], row["failed"], row["detail"]) == (False, 1, note.path)


def test_a_heading_in_an_aside_is_not_closed(built, tmp_path):
    plan_, folder = copy(built, SAME_T, tmp_path)
    path = folder / "asides" / "Aside 00003.md"
    path.write_text(path.read_text() + "\n## Notes\n")
    row = check(proof.prove(plan_, folder, None), "asides_closed")
    assert (row["passed"], row["failed"], row["detail"]) == (False, 1, "asides/Aside 00003.md")


def test_an_added_title_of_a_larger_vault_is_not_unique(built, tmp_path):
    plan_, folder = copy(built, SAME_T, tmp_path)
    trial = {n.title for n in build.source_notes("T")}
    title = min(t for t in proof_text.xl_titles() - trial if re.fullmatch(r"[A-Za-z ]+", t))
    (folder / "asides" / "Aside 00004.md").rename(folder / "asides" / f"{title}.md")
    row = check(proof.prove(plan_, folder, None), "titles_unique")
    assert (row["passed"], row["failed"], row["detail"]) == (False, 1, title)


def test_a_missing_evidence_note_changes_the_questions(built, tmp_path):
    plan_, folder = copy(built, TEXT_T, tmp_path)
    (path,) = folder.rglob("INC-1083.md")
    path.unlink()
    row = check(proof.prove(plan_, folder, None), "questions_unchanged")
    assert (row["passed"], row["failed"], row["detail"]) == (
        False, 1, "missing evidence INC-1083")


def test_a_new_backlink_of_the_asked_type_changes_a_backlink_answer(built, tmp_path):
    plan_, folder = copy(built, TEXT_T, tmp_path)
    # L002 asks which logs link to the meeting "2022-08-20 Miabeim sync".
    note = plain_distractors(plan_, "log")[0]
    path = folder / note.path
    path.write_text(path.read_text() + "\nSee [[2022-08-20 Miabeim sync]].\n")
    row = check(proof.prove(plan_, folder, None), "backlink_answers")
    assert (row["passed"], row["failed"], row["detail"]) == (False, 1, "L002")

"""Variant vaults built at vault-L size into a temporary folder
(lrr.next.same_subject.build). Skipped where data/vault/L has not been generated."""

import json

import pytest

from lrr.corpus import ROOT, chunk_documents
from lrr.next.same_subject import build, plan
from lrr.next.same_subject.mentions import strip_mention
from lrr.next.same_subject.settings import BY_LABEL
from lrr.next.same_subject.stems import chunk_df
from lrr.vault.build import make
from lrr.vault.parse import load_vault

L_ROOT = ROOT / "data" / "vault" / "L"
pytestmark = pytest.mark.skipif(not L_ROOT.exists(), reason="data/vault/L not generated")


@pytest.fixture(scope="module")
def df():
    return plan.project_df(build.S_ROOT)


@pytest.fixture(scope="module")
def vaults(tmp_path_factory, df):
    root = tmp_path_factory.mktemp("vaults")
    out = {}
    for label in ("vault-mention-text-L", "vault-mention-link-L", "vault-same-link-L"):
        built, manifest, wrote = build.ensure(BY_LABEL[label], root, df)
        assert wrote
        out[label] = (built, manifest, build.vault_dir(label, root))
    return out


def test_mention_text_l_holds_the_planned_notes(vaults):
    built, manifest, folder = vaults["vault-mention-text-L"]
    files = build.read_files(folder)
    assert len(files) == 3160
    assert manifest["notes"] == 3160
    assert manifest["mentions"] == 1771
    assert not set(manifest["mentions_by_type"]) & {"incident", "decision", "project"}
    assert manifest["s_notes"] == 395
    on_disk = json.loads((folder / "MANIFEST.json").read_text())
    assert on_disk["sha256"] == build.digest(files) == manifest["sha256"]
    assert json.loads((folder / "MENTIONS.json").read_text()) == built.mentions


def test_s_notes_are_byte_identical_and_mentions_strip_off(vaults):
    _, _, folder = vaults["vault-mention-text-L"]
    files = build.read_files(folder)
    s_files = build.read_files(build.S_ROOT)
    assert all(files[p] == text for p, text in s_files.items())
    published = build.read_files(L_ROOT)
    assert set(files) == set(published)
    others = [p for p in files if p not in s_files]
    assert len(others) == 2765
    stripped = [strip_mention(files[p], p.rsplit("/", 1)[1].removesuffix(".md")) for p in others]
    assert all(text == published[p] for p, (text, _) in zip(others, stripped, strict=True))
    assert sum(m is not None for _, m in stripped) == 1771


def test_names_keep_their_share_at_l(vaults):
    _, _, folder = vaults["vault-mention-text-L"]
    texts = {p.rsplit("/", 1)[1].removesuffix(".md"): t
             for p, t in build.read_files(folder).items()}
    chunks = chunk_documents(texts, 256, 32)
    assert len(chunks) == 3440
    assert chunk_df(chunks, ["vluho", "quoudirn"]) == {"vluho": 64, "quoudirn": 104}


def test_link_mode_gives_a_project_its_carriers_as_backlinks(vaults):
    _, _, folder = vaults["vault-mention-link-L"]
    assert len(load_vault(folder).backlinks["Project Vluho"]) == 61


def test_family_same_replaces_every_other_note_with_an_aside(vaults):
    _, manifest, folder = vaults["vault-same-link-L"]
    files = build.read_files(folder)
    assert len(files) == 3160
    assert sum(p.startswith("asides/") for p in files) == 2765
    assert manifest["mentions_by_project"]["Project Vluho"] == 56
    assert len(load_vault(folder).backlinks["Project Vluho"]) == 5 + 56


def test_text_and_link_differ_only_in_the_mention_brackets(vaults):
    text_built, _, text_folder = vaults["vault-mention-text-L"]
    link_built, _, link_folder = vaults["vault-mention-link-L"]
    assert text_built.mentions == link_built.mentions
    a, b = build.read_files(text_folder), build.read_files(link_folder)
    changed = [p for p in a if a[p] != b[p]]
    assert len(changed) == 1771
    by_path = {p: text_built.mentions[p.rsplit("/", 1)[1].removesuffix(".md")]
               for p in changed}
    assert all(b[p].replace(f"[[{by_path[p]}]]", by_path[p], 1) == a[p] for p in changed)


def test_building_again_gives_the_same_vault_and_skips_the_write(vaults, df):
    _, manifest, folder = vaults["vault-mention-text-L"]
    again = build.variant_files(BY_LABEL["vault-mention-text-L"], df)
    assert build.digest(again.files) == manifest["sha256"]
    _, second, wrote = build.ensure(BY_LABEL["vault-mention-text-L"], folder.parent, df)
    assert not wrote
    assert second["sha256"] == manifest["sha256"]


def test_source_notes_equal_make_and_s_is_a_prefix():
    assert [n.text() for n in build.source_notes("L")] == [n.text() for n in make("L")[1]]
    trial = build.source_notes("T")
    assert len(trial) == 553
    assert [n.text() for n in trial[:395]] == [n.text() for n in make("S")[1]]


def test_variants_are_never_written_into_the_published_vaults():
    with pytest.raises(ValueError, match="never written under data/vault"):
        build.check_root(ROOT / "data" / "vault" / "next")


def test_a_foreign_folder_is_not_replaced(tmp_path, df):
    folder = build.vault_dir("vault-mention-text-T", tmp_path)
    folder.mkdir(parents=True)
    (folder / "MANIFEST.json").write_text(json.dumps({"label": "something else"}))
    with pytest.raises(ValueError, match="is not the folder of vault-mention-text-T"):
        build.ensure(BY_LABEL["vault-mention-text-T"], tmp_path, df)

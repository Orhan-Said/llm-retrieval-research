"""A variant step can be stopped and started again (lrr.next.same_subject.build and run):
an interrupted vault build is rebuilt on the next run, the published vaults are
hashed around every build, and a variant runs only after a full bm25 re-run of the
vault it is compared with. Uses the trial size T, so nothing large is built."""

import json
from pathlib import Path

import pytest

from lrr.next import common
from lrr.next.same_subject import build, plan, run
from lrr.next.same_subject.settings import BY_LABEL

TRIAL = BY_LABEL["vault-mention-text-T"]
NOTES_T = 553


class Stop(Exception):
    """Stands for Ctrl-C or the process being killed partway through a write."""


@pytest.fixture(scope="module")
def df():
    return plan.project_df(build.S_ROOT)


def stop_after(monkeypatch, writes: int) -> None:
    """Make the `writes`-th file write of the build raise Stop."""
    real = Path.write_text
    calls = {"n": 0}

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == writes:
            raise Stop
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", flaky)


def test_an_interrupted_build_is_rebuilt_on_the_next_run(tmp_path, df, monkeypatch):
    with monkeypatch.context() as patch:
        stop_after(patch, 100)
        with pytest.raises(Stop):
            build.ensure(TRIAL, tmp_path, df)
    _, manifest, wrote = build.ensure(TRIAL, tmp_path, df)
    assert wrote
    folder = build.vault_dir(TRIAL.label, tmp_path)
    files = build.read_files(folder)
    assert len(files) == NOTES_T
    assert build.digest(files) == manifest["sha256"]
    assert json.loads((folder / "MANIFEST.json").read_text())["label"] == TRIAL.label
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mention-text-T"]


def test_an_interrupted_rewrite_keeps_the_old_folder_whole(tmp_path, df, monkeypatch):
    _, manifest, _ = build.ensure(TRIAL, tmp_path, df)
    folder = build.vault_dir(TRIAL.label, tmp_path)
    damaged = folder / "people" / "Kofi Delacroix.md"
    damaged.write_text(damaged.read_text() + "x")
    with monkeypatch.context() as patch:
        stop_after(patch, 100)
        with pytest.raises(Stop):
            build.ensure(TRIAL, tmp_path, df)
    assert (folder / "MANIFEST.json").exists()
    assert len(build.read_files(folder)) == NOTES_T
    _, again, wrote = build.ensure(TRIAL, tmp_path, df)
    assert wrote
    assert build.digest(build.read_files(folder)) == again["sha256"] == manifest["sha256"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mention-text-T"]


def test_a_foreign_partial_folder_is_not_removed(tmp_path, df):
    partial = tmp_path / "mention-text-T.partial"
    partial.mkdir()
    (partial / "MANIFEST.json").write_text(json.dumps({"label": "something else"}))
    with pytest.raises(ValueError, match="is not a partial build of vault-mention-text-T"):
        build.ensure(TRIAL, tmp_path, df)
    assert (partial / "MANIFEST.json").exists()


def test_a_published_vault_changed_during_the_build_stops_it(tmp_path, df, monkeypatch):
    hashes = iter(["a", "b"])
    monkeypatch.setattr(build, "source_hash", lambda size: next(hashes))
    with pytest.raises(RuntimeError, match="changed during the build"):
        build.ensure(TRIAL, tmp_path, df)
    monkeypatch.setattr(build, "source_hash", lambda size: "a")
    _, manifest, wrote = build.ensure(TRIAL, tmp_path, df)
    assert not wrote
    assert manifest["label"] == TRIAL.label


def test_the_source_hash_sees_one_changed_byte(tmp_path, monkeypatch):
    published = tmp_path / "vault"
    note = published / "S" / "people" / "A.md"
    note.parent.mkdir(parents=True)
    note.write_text("alpha\n")
    monkeypatch.setattr(build, "PUBLISHED_VAULTS", published)
    monkeypatch.setattr(build, "S_ROOT", published / "S")
    before = build.source_hash("T")
    assert build.source_hash("T") == before
    note.write_text("alphb\n")
    assert build.source_hash("T") != before


def reproduce_row(questions: int, limited: bool, code: str = "codeA") -> dict:
    return {"corpus": "vault-S", "method": "bm25", "embedder": "bge-base",
            "questions": questions, "limited": limited, "reproduces": True, "code": code,
            "commit": "c1"}


def test_the_gate_wants_a_full_bm25_re_run_at_this_code(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    with pytest.raises(SystemExit, match="run --only vault-S first"):
        run.gate_passed(TRIAL, "codeA", 160, dev=False)
    common.write_rows("same_subject", "reproduce/vault-S", [reproduce_row(160, False)])
    run.gate_passed(TRIAL, "codeA", 160, dev=False)
    with pytest.raises(SystemExit, match="run --only vault-S first"):
        run.gate_passed(TRIAL, "codeB", 160, dev=False)


def test_the_gate_refuses_a_limited_re_run_outside_a_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    common.write_rows("same_subject", "reproduce/vault-S", [reproduce_row(7, True)])
    with pytest.raises(SystemExit, match="ran 7 questions, not all"):
        run.gate_passed(TRIAL, "codeA", 160, dev=False)
    with pytest.raises(SystemExit, match="ran 7 questions, this pass runs 6"):
        run.gate_passed(TRIAL, "codeA", 6, dev=True)
    run.gate_passed(TRIAL, "codeA", 7, dev=True)


def test_index_rows_say_when_the_pass_ran_and_under_what_load():
    base = {"code": "codeA", "commit": "c1", "at": "2026-12-09T10:00:00", "load1": 2.5,
            "chunk": [256, 32]}
    (line,) = run.index_rows("vault-S", [{"step": "read", "repeat": 0, "seconds": 1.0,
                                          "items": 395}], run.with_pass(base))
    assert line == {"corpus": "vault-S", "embedder": "bge-base", "step": "read",
                    "repeat": 0, "seconds": 1.0, "items": 395, "bytes": None,
                    "code": "codeA", "commit": "c1", "at": "2026-12-09T10:00:00",
                    "load1": 2.5}

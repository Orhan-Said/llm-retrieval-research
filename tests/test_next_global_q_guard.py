"""Every paid command refuses uncommitted code before it reads a key or spends anything,
when its rows would go to the repository's results. Without this, the first refusal
came from `append_row` after a call had been paid, and that call's row was lost."""

import pytest

from lrr import keys
from lrr.next import common
from lrr.next.global_q import judge, paid, preflight, rereduce, run, stage, summaries

COMMANDS = [(stage.main, "stage"), (run.main, "run"), (summaries.main, "summaries"),
            (rereduce.main, "rereduce"), (judge.main, "judge"),
            (preflight.main, "preflight")]


@pytest.fixture
def dirty_repo(tmp_path, monkeypatch):
    """The repository's results folder is a scratch one, and the code reads as dirty."""
    results = tmp_path / "results"
    monkeypatch.setattr(common, "REPO_RESULTS", results)
    monkeypatch.setattr(common, "RAW_NEXT", results / "raw" / "next")
    monkeypatch.setattr(common, "versions",
                        lambda: {"code": "abc1234567+dirty.0f0f0f0f", "commit": "abc1234"})
    monkeypatch.setattr(keys, "ENV_FILE", tmp_path / "absent.env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return results


@pytest.mark.parametrize(("main", "name"), COMMANDS, ids=[name for _, name in COMMANDS])
def test_a_paid_command_refuses_uncommitted_code_before_anything_else(dirty_repo, monkeypatch,
                                                                      main, name):
    monkeypatch.setattr("sys.argv", [name, "--corpus", "vault-S", "--max-usd", "4"])
    with pytest.raises(ValueError, match="has uncommitted changes"):
        main()
    assert not dirty_repo.exists()  # nothing was written


def test_the_guard_lets_a_trial_folder_take_uncommitted_code(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "REPO_RESULTS", tmp_path / "results")
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "trial" / "raw" / "next")
    monkeypatch.setattr(common, "versions",
                        lambda: {"code": "abc1234567+dirty.0f0f0f0f", "commit": "abc1234"})
    assert paid.refuse_uncommitted()["code"] == "abc1234567+dirty.0f0f0f0f"

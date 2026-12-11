"""scripts/run_llm.sh with a stand-in for `uv` that records each command and can
stop like a run at its spend cap (status 3): nothing is paid for or run."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_llm.sh"
AGENTS = ["agentic_search", "agentic_vault", "agentic_hybrid"]
FAKE_UV = """#!/usr/bin/env bash
echo "$*" >> "$UV_LOG"
case "$*" in *"$STOP_ON"*) [ -n "$STOP_ON" ] && exit 3 ;; esac
exit 0
"""


def run_script(tmp_path: Path, stage: str, stop_on: str = "", max_usd: str = "") -> tuple[
        int, list[str]]:
    """Run the stage from a copy of the script; return its status and the commands."""
    root = tmp_path / "copy"
    (root / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "scripts" / "run_llm.sh")
    (root / ".env").write_text("")  # the script only checks that the file exists
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    (bin_dir / "uv").chmod(0o755)
    log = tmp_path / "uv.log"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "UV_LOG": str(log),
           "STOP_ON": stop_on, "MAX_USD": max_usd}
    for name in ("VAULT_ARMS", "PUBLIC_ARMS", "JUDGED_VAULT", "JUDGED_PUBLIC", "REPEATS"):
        env.pop(name, None)
    done = subprocess.run(["bash", str(root / "scripts" / "run_llm.sh"), stage], env=env,
                          capture_output=True, text=True, timeout=60, check=False)
    return done.returncode, log.read_text().splitlines() if log.exists() else []


def arms_of(command: str) -> list[str]:
    return command.split("--arms ", 1)[1].split()


def caps(commands: list[str]) -> list[float]:
    return [float(cap) for c in commands for cap in re.findall(r"--max-usd (\S+)", c)]


def test_the_pilot_runs_the_agent_arms_first_under_four_caps_below_a_dollar(tmp_path):
    status, commands = run_script(tmp_path, "pilot")
    assert status == 0
    modules = [c.split()[3] for c in commands]
    assert modules == ["lrr.arms.kg", "lrr.run_generation", "lrr.run_generation", "lrr.judge",
                       "lrr.summary_generation", "lrr.summary_judge", "lrr.summary_answers"]
    vault, public = arms_of(commands[1]), arms_of(commands[2])
    assert vault[:3] == AGENTS and "kg_rag" not in vault and len(vault) == 15
    assert public[0] == "agentic_hybrid" and len(public) == 9
    assert caps(commands) == [0.10, 0.44, 0.30, 0.15]
    assert sum(caps(commands)) == pytest.approx(0.99)


@pytest.mark.parametrize(("stage", "runs"), [("pilot", 4), ("answers", 2), ("judge", 3)])
def test_a_run_stopped_at_its_cap_stops_the_stage_before_the_summaries(tmp_path, stage, runs):
    stop_on = "lrr.run_generation" if stage != "judge" else "lrr.judge"
    status, commands = run_script(tmp_path, stage, stop_on=stop_on, max_usd="10")
    assert status == 3
    assert stop_on in commands[-1]  # the first run that stopped was the last command
    assert len(commands) < runs
    assert not any("summary" in c for c in commands)


def test_the_graph_stage_stops_before_the_summaries_too(tmp_path):
    status, commands = run_script(tmp_path, "graph", stop_on="lrr.arms.kg", max_usd="2")
    assert (status, len(commands)) == (3, 1)


@pytest.mark.parametrize("stage", ["graph", "answers", "judge"])
def test_every_stage_ends_with_the_three_summaries_the_answer_tables_last(tmp_path, stage):
    status, commands = run_script(tmp_path, stage, max_usd="10")
    assert status == 0
    assert [c.split()[3] for c in commands[-3:]] == [
        "lrr.summary_generation", "lrr.summary_judge", "lrr.summary_answers"]

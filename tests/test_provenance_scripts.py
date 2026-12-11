"""The retrieval script's settings: checked by reading and by bash, no stage is run."""

import os
import subprocess

import pytest

from lrr.corpus import ROOT

SCRIPT = ROOT / "scripts" / "run_retrieval.sh"


def test_the_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0


def test_an_unknown_stage_stops_the_script_before_any_work():
    done = subprocess.run([str(SCRIPT)], env={**os.environ, "STAGES": "nonsense"},
                          capture_output=True, text=True, check=False, timeout=30)
    assert (done.returncode, done.stdout) == (2, "")
    assert done.stderr == "unknown stage 'nonsense' (quality small latency index summary)\n"


def test_latency_rounds_have_their_own_variable():
    # bench_storage.sh reads ROUNDS, and run_llm_free.sh runs both in one environment
    text = SCRIPT.read_text()
    assert '--rounds "${LATENCY_ROUNDS:-5}"' in text
    assert "${ROUNDS" not in text
    assert "LATENCY_ROUNDS=5 PER_TYPE=15 ./scripts/run_retrieval.sh" in text


def stub(folder, name, body):
    path = folder / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


@pytest.mark.parametrize(("settings", "rounds"), [
    ({"LATENCY_ROUNDS": "3", "ROUNDS": "9"}, "3"),  # ROUNDS belongs to bench_storage.sh
    ({"ROUNDS": "9"}, "5")])
def test_the_latency_stage_passes_latency_rounds_and_ignores_rounds(tmp_path, settings, rounds):
    # uv and uptime are stand-ins that only record their call, so no stage runs
    stub(tmp_path, "uv", 'printf \'%s\\n\' "$*" >> "$UV_CALLS"')
    stub(tmp_path, "uptime", "echo 'up 1 day, load averages: 1.00 1.00 1.00'")
    calls = tmp_path / "calls"
    env = {k: v for k, v in os.environ.items() if k not in ("LATENCY_ROUNDS", "ROUNDS")}
    env |= {"PATH": f"{tmp_path}:{env['PATH']}", "UV_CALLS": str(calls), "STAGES": "latency",
            "CORPORA": "toy", "PER_TYPE": "2", **settings}
    done = subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True,
                          check=False, timeout=30)
    assert (done.returncode, done.stdout) == (0, "== latency toy bge-base (1.00 1.00 1.00)\n")
    assert calls.read_text() == (f"run python -m lrr.retrieval.latency --corpus toy --embedder "
                                 f"bge-base --rounds {rounds} --per-type 2\n")

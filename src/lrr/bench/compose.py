"""Restarting one service of docker-compose.yml from the repository root.

Neo4j Community can neither drop its database nor be asked for a checkpoint
(`CALL db.checkpoint()` is not registered on the 5.26 Community server), so the
benchmark gets an empty store by recreating the service's volume, and a
checkpointed one by a clean shutdown. Only the named service and volume are
touched.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable

from lrr.corpus import ROOT

COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml")]


def _run(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)


def _check(done: subprocess.CompletedProcess) -> None:
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(done.args)} failed: {done.stderr.strip()[:300]}")


def recreate(service: str, volume: str) -> None:
    """Remove the service's container and its named volume, then start it again on a
    new, empty volume. A volume that is already gone is fine; one that cannot be
    removed stops the run, since the next build would not start empty."""
    _check(_run([*COMPOSE, "rm", "--stop", "--force", service]))
    removed = _run(["docker", "volume", "rm", volume])
    if removed.returncode != 0 and "no such volume" not in removed.stderr.lower():
        _check(removed)
    _check(_run([*COMPOSE, "up", "-d", service]))


def restart_clean(service: str, grace_s: int) -> None:
    """Stop the service with `grace_s` seconds to shut down cleanly, then start it."""
    _check(_run([*COMPOSE, "stop", "--timeout", str(grace_s), service]))
    _check(_run([*COMPOSE, "start", service]))


def wait_until(ready: Callable[[], bool], timeout: float, step: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while not ready():
        if time.monotonic() > deadline:
            raise TimeoutError(f"not ready after {timeout:.0f} s")
        time.sleep(step)

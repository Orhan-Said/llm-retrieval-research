"""The memory watcher of the concurrency benchmark must not outlive its cell.

Ending a `docker exec` client leaves the process it started running inside the
container. A watcher that only ended its client therefore left one shell loop behind
per cell, and those loops together used enough CPU to make the quiet gate refuse every
later round. The watcher kills its loop by pid, and the loop is bounded in case the run
dies before it can.

The last test needs the Postgres container:

    LRR_DOCKER_TESTS=1 uv run pytest tests/test_next_store_ops_sampler.py -o addopts=''
"""

import os
import subprocess
import time

import pytest

from lrr.next.store_ops.resources import (
    MEMORY_LOOP_MAX_S,
    MEMORY_POLL_S,
    MemorySampler,
    memory_loop,
)
from lrr.next.store_ops.settings import PG_CONTAINER


class FakeProcess:
    def __init__(self, lines: list[str]) -> None:
        self.stdout = iter(lines)
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


def watch(lines: list[str]) -> tuple[MemorySampler, FakeProcess, list[list[str]], list]:
    """One watcher over a fake `docker exec` that prints `lines`, and what it ran."""
    process = FakeProcess(lines)
    started: list = []
    sent: list[list[str]] = []

    def popen(command: list[str], **kwargs: object) -> FakeProcess:
        started.append((command, kwargs))
        return process

    with MemorySampler("box", popen=popen, run=sent.append) as sampler:
        pass
    return sampler, process, sent, started


def test_the_loop_prints_its_pid_and_ends_by_itself():
    loop = memory_loop(0.5, 600.0)
    assert loop.startswith("echo pid $$; ")
    assert "while [ $i -lt 1200 ]" in loop
    assert "while true" not in loop
    assert "grep '^anon ' /sys/fs/cgroup/memory.stat; sleep 0.5; i=$((i + 1))" in loop


def test_the_default_loop_is_bounded_by_the_settings():
    assert memory_loop() == memory_loop(MEMORY_POLL_S, MEMORY_LOOP_MAX_S)
    assert f"-lt {round(MEMORY_LOOP_MAX_S / MEMORY_POLL_S)} ]" in memory_loop()


def test_exit_kills_the_loop_inside_the_container_by_its_pid():
    sampler, process, sent, started = watch(["pid 4242\n", "anon 1000\n", "anon 3000\n",
                                             "anon 2000\n"])
    assert sent == [["docker", "exec", "box", "sh", "-c", "kill 4242"]]
    assert process.terminated
    assert sampler.anon_max == 3000
    assert sampler.pid == 4242
    assert started[0][0] == ["docker", "exec", "box", "sh", "-c", memory_loop()]


def test_exit_sends_no_kill_when_the_loop_never_started():
    sampler, process, sent, _started = watch([])
    assert sent == []
    assert process.terminated
    assert sampler.anon_max == 0
    assert sampler.pid is None


def watchers(container: str) -> int:
    # `docker top` needs the pid column to tell the container's processes apart.
    top = subprocess.run(["docker", "top", container, "-eo", "pid,args"],
                         capture_output=True, text=True, check=True)
    return sum("memory.stat" in line for line in top.stdout.splitlines())


@pytest.mark.skipif(os.environ.get("LRR_DOCKER_TESTS") != "1",
                    reason="set LRR_DOCKER_TESTS=1 with the containers running")
def test_a_watcher_leaves_no_loop_behind_in_a_real_container():
    container = PG_CONTAINER
    before = watchers(container)
    with MemorySampler(container) as sampler:
        time.sleep(1.5)
        assert watchers(container) == before + 1
    time.sleep(1.0)
    assert watchers(container) == before
    assert sampler.anon_max > 0

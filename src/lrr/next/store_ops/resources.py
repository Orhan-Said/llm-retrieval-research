"""What the concurrency benchmark measures about the machine, the rule that names the
limiting resource of a cell, and the gate that waits for a quiet machine.

Clients, the Docker VM and other work share one pool of cores, so the host's CPU time
is split from measurement: this run's processes, the VM's processes (found by name),
and the rest. Container CPU and pressure stalls are read from each container's cgroup
files with `docker exec`.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Self

import numpy as np
import psutil

from lrr.next.store_ops.settings import (
    BANDWIDTH_SHARE,
    EXACT_STORES,
    GENERATOR_RATIO_MAX,
    GIL_CORES,
    RPC_RATIO_MAX,
    SATURATED,
    SERVER_STORES,
    STALL_SHARE,
    THREAD_PROCESS_MIN,
    VM_GAP_CORES,
)

# The Docker Desktop VM and the backend that forwards its ports, found by name.
VM_NAMES = ("com.apple.Virtualization.VirtualMachine", "com.docker.backend")
CGROUP = "/sys/fs/cgroup"
MEMORY_POLL_S = 0.5
MEMORY_LOOP_MAX_S = 600.0  # a watcher that nothing stopped ends by itself
PID_WAIT_S = 5.0


def _run(command: list[str]) -> str:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(command)} failed: {done.stderr.strip()[:300]}")
    return done.stdout


def _try(command: list[str]) -> None:
    """Run a command whose failure changes nothing, such as ending a loop that has
    already ended."""
    subprocess.run(command, capture_output=True, check=False, timeout=30)


def memory_loop(poll_s: float = MEMORY_POLL_S, max_s: float = MEMORY_LOOP_MAX_S) -> str:
    """The shell loop of one memory watcher. It prints its pid first, because ending
    the `docker exec` client leaves the loop running inside the container: the watcher
    ends it by that pid. The count ends a loop whose run died before it could."""
    polls = round(max_s / poll_s)
    return (f"echo pid $$; i=0; while [ $i -lt {polls} ]; do "
            f"grep '^anon ' {CGROUP}/memory.stat; sleep {poll_s}; i=$((i + 1)); done")


def docker_vm() -> dict:
    info = json.loads(_run(["docker", "info", "--format", "{{json .}}"]))
    return {"ncpu": int(info["NCPU"]), "mem_bytes": int(info["MemTotal"])}


def containers() -> list[str]:
    return sorted(_run(["docker", "ps", "--format", "{{.Names}}"]).split())


def cgroup_counters(container: str) -> dict[str, int]:
    """CPU time used and the `some` stall totals (microseconds) of one container."""
    text = _run(["docker", "exec", container, "sh", "-c",
                 f"cat {CGROUP}/cpu.stat; for f in cpu memory io; do "
                 f"echo $f $(grep '^some' {CGROUP}/$f.pressure); done"])
    counters: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if parts[:1] == ["usage_usec"]:
            counters["usage_usec"] = int(parts[1])
        elif len(parts) > 1 and parts[1] == "some":
            total = next(p for p in parts if p.startswith("total="))
            counters[f"{parts[0]}_stall_usec"] = int(total.split("=")[1])
    return counters


def container_limits(container: str) -> dict[str, str]:
    text = _run(["docker", "exec", container, "cat", f"{CGROUP}/cpu.max",
                 f"{CGROUP}/memory.max"]).splitlines()
    return {"cpu_max": text[0].strip(), "memory_max": text[1].strip()}


class MemorySampler:
    """One long-lived `docker exec` that prints the container's anonymous memory every
    half second; the cell keeps the largest value. memory.peak is not used: it is a
    high-water mark since the container started. Leaving the block ends the loop
    inside the container, so no cell leaves CPU use behind for the next one."""

    def __init__(self, container: str, popen: Callable = subprocess.Popen,
                 run: Callable[[list[str]], object] = _try) -> None:
        self.container = container
        self.anon_max = 0
        self.pid: int | None = None
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self._popen = popen
        self._run = run
        self._pid_known = threading.Event()

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        for line in self.process.stdout:
            parts = line.split()
            if parts[:1] == ["pid"]:
                self.pid = int(parts[1])
                self._pid_known.set()
            elif parts[:1] == ["anon"]:
                self.anon_max = max(self.anon_max, int(parts[1]))
        self._pid_known.set()  # the output ended: no pid will come any more

    def __enter__(self) -> Self:
        self.process = self._popen(["docker", "exec", self.container, "sh", "-c",
                                    memory_loop()], stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        assert self.process is not None and self.thread is not None
        self._pid_known.wait(timeout=PID_WAIT_S)
        if self.pid is not None:
            self._run(["docker", "exec", self.container, "sh", "-c", f"kill {self.pid}"])
        self.process.terminate()
        self.process.wait(timeout=10)
        self.thread.join(timeout=10)


def host_sample(own_pids: set[int]) -> dict[str, float]:
    """Host busy CPU seconds, and those of this run's processes and of the VM.
    A process that cannot be read is counted in `unreadable`, so a share that misses
    it can be seen."""
    times = psutil.cpu_times()
    busy = sum(times) - times.idle - getattr(times, "iowait", 0.0)
    own = vm = 0.0
    unreadable = 0
    for proc in psutil.process_iter(["pid", "name"]):
        is_vm = proc.info["name"] in VM_NAMES
        if proc.info["pid"] not in own_pids and not is_vm:
            continue
        try:
            cpu = proc.cpu_times()
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            unreadable += 1
            continue
        used = cpu.user + cpu.system
        own, vm = (own, vm + used) if is_vm else (own + used, vm)
    return {"busy_s": busy, "own_s": own, "vm_s": vm, "unreadable": unreadable,
            "at": time.perf_counter()}


def host_split(before: dict, after: dict) -> dict[str, float]:
    """Cores used between two samples: host busy, this run, the VM, everything else."""
    wall = after["at"] - before["at"]
    busy = (after["busy_s"] - before["busy_s"]) / wall
    client = (after["own_s"] - before["own_s"]) / wall
    vm = (after["vm_s"] - before["vm_s"]) / wall
    return {"host_busy_cores": busy, "client_host_cores": client, "vm_cores": vm,
            "other_cores": busy - client - vm,
            "unreadable_processes": max(before["unreadable"], after["unreadable"])}


def own_pids() -> set[int]:
    me = psutil.Process(os.getpid())
    return {me.pid, *(child.pid for child in me.children(recursive=True))}


def copy_bandwidth(gib: float = 1.0, repeats: int = 5) -> float:
    """GB per second read by a large array copy (median of `repeats`): the yardstick
    for how many bytes per second an exact scan can read."""
    source = np.ones(int(gib * 2**30 / 4), dtype=np.float32)
    target = np.empty_like(source)
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        np.copyto(target, source)
        seconds.append(time.perf_counter() - start)
    return float(source.nbytes / np.median(seconds) / 1e9)


def limiter(cell: dict, vm: dict) -> tuple[str, dict]:
    """The first rule that holds names the limiting resource; the numbers behind it
    are returned beside the label."""
    store, kind = cell["store"], cell["client_kind"]
    if (cell.get("generator_ratio") or 0) > GENERATOR_RATIO_MAX:
        return "generator", {"generator_ratio": cell["generator_ratio"]}
    if store in SERVER_STORES and (cell.get("rpc_ratio") or 0) > RPC_RATIO_MAX:
        return "round trip", {"rpc_ratio": cell["rpc_ratio"]}
    low, high = GIL_CORES
    ratio = cell.get("thread_over_process")
    if (kind == "thread" and cell["clients"] > 1 and low <= cell["client_cores"] <= high
            and ratio is not None and ratio < THREAD_PROCESS_MIN):
        return "client GIL", {"client_cores": cell["client_cores"], "thread_over_process": ratio}
    scanned = cell.get("bytes_scanned_per_s")
    if (store in EXACT_STORES and scanned is not None
            and scanned / 1e9 >= BANDWIDTH_SHARE * cell["copy_gbps"]):
        return "memory bandwidth", {"bytes_scanned_per_s": scanned,
                                    "copy_gbps": cell["copy_gbps"]}
    if cell["host_busy_cores"] >= SATURATED * cell["host_cores"]:
        shares = {"CPU (client)": cell["client_cores"], "CPU (server VM)": cell["vm_cores"],
                  "CPU (other work)": cell["other_cores"]}
        numbers = {"host_busy_cores": cell["host_busy_cores"], **shares,
                   "containers_cores": cell.get("containers_cores")}
        if (cell.get("containers_cores") or 0.0) > cell["vm_cores"] + VM_GAP_CORES:
            # The containers' own cgroups saw more CPU than the host gave the VM's
            # processes: host accounting missed VM time, or the guest counted time its
            # vCPUs were not running. Either way the server and other-work shares
            # cannot be told apart, so no CPU share is named.
            return "unknown (VM accounting)", numbers
        return max(shares, key=lambda name: shares[name]), numbers
    if (cell.get("memory_stall") or 0) >= STALL_SHARE or (
            cell.get("anon_max_bytes") or 0) >= SATURATED * vm["mem_bytes"]:
        return "server memory", {"memory_stall": cell.get("memory_stall"),
                                 "anon_max_bytes": cell.get("anon_max_bytes")}
    if (cell.get("io_stall") or 0) >= STALL_SHARE:
        return "server I/O", {"io_stall": cell["io_stall"]}
    return "none saturated (latency-bound)", {}


def quiet_gate(sample: Callable[[], dict], clock: Callable[[], float],
               sleep: Callable[[float], None], watch_s: float, poll_s: float,
               timeout_s: float, other_cores: float, container_cores: float) -> dict:
    """Poll every `poll_s` until the samples have been quiet for `watch_s` without a
    break, or `timeout_s` has passed. Each sample is the load since the previous
    poll: `other_cores` (host work that is neither this run nor the VM) and
    `container_cores` (all containers together)."""
    start = clock()
    quiet_since: float | None = None
    last: dict = {}
    while True:
        last = sample()
        now = clock()
        quiet = (last["other_cores"] < other_cores
                 and last["container_cores"] < container_cores)
        quiet_since = (quiet_since if quiet_since is not None else now) if quiet else None
        if quiet_since is not None and now - quiet_since >= watch_s:
            return {"passed": True, "skipped": False, "waited_s": now - start, **last}
        if now - start >= timeout_s:
            return {"passed": False, "skipped": True, "waited_s": now - start, **last}
        sleep(poll_s)


def machine_load() -> dict[str, float]:
    one, five, fifteen = os.getloadavg()
    return {"load1": round(one, 2), "load5": round(five, 2), "load15": round(fifteen, 2)}

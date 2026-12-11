"""The closed-loop client, the merge of client results, the limiter rule and the quiet
gate of the concurrency benchmark, on fake clocks and literal cells."""

import numpy as np
import pytest

from lrr.next.store_ops.load import ThreadClients, client_loop, client_share, merge
from lrr.next.store_ops.resources import limiter, quiet_gate


class Ticks:
    """A clock that moves only when a query runs: `step` hundredths per query."""

    def __init__(self, step: int):
        self.now, self.step = 0, step

    def clock(self) -> float:
        return self.now / 100

    def search(self, _vector):
        self.now += self.step
        return [1, 2]


QUERIES = np.zeros((3, 2), dtype=np.float32)


def test_client_loop_runs_to_the_minimum_count():
    ticks = Ticks(1)
    result = client_loop(ticks.search, QUERIES, offset=1, start=0.0, warmup_s=0.05,
                         min_s=0.10, min_n=20, max_s=1.0, clock=ticks.clock)
    assert result["queries"] == 20
    assert result["warmup_queries"] == 5
    assert result["measure_s"] == pytest.approx(0.20)
    assert result["query_index"][:4] == [0, 1, 2, 0]  # offset 1, 5 warm-up queries
    assert result["ids"][0] == [1, 2]
    assert len(result["latencies_ms"]) == 20


def test_client_loop_without_record_keeps_only_the_count():
    ticks = Ticks(1)
    result = client_loop(ticks.search, QUERIES, offset=0, start=0.0, warmup_s=0.0,
                         min_s=0.10, min_n=20, max_s=1.0, clock=ticks.clock, record=False)
    assert result["queries"] == 20
    assert (result["latencies_ms"], result["ids"], result["query_index"]) == ([], [], [])


def test_client_loop_stops_at_the_cap():
    ticks = Ticks(50)
    result = client_loop(ticks.search, QUERIES, offset=0, start=0.0, warmup_s=0.0,
                         min_s=0.10, min_n=400, max_s=3.0, clock=ticks.clock)
    assert result["queries"] == 6


def test_client_loop_counts_errors_without_latency():
    calls = {"n": 0}
    now = {"t": 0}

    def search(_vector):
        calls["n"] += 1
        now["t"] += 1
        if calls["n"] % 2:
            raise RuntimeError("down")
        return [3]

    result = client_loop(search, QUERIES, offset=0, start=0.0, warmup_s=0.0, min_s=0.0,
                         min_n=4, max_s=10.0, clock=lambda: now["t"] / 100)
    assert (result["queries"], result["errors"]) == (4, 2)
    assert result["failures"] == {"RuntimeError": 2}
    assert len(result["latencies_ms"]) == 2


def test_client_loop_counts_warm_up_errors_instead_of_dying():
    calls = {"n": 0}
    now = {"t": 0}

    def search(_vector):
        calls["n"] += 1
        now["t"] += 1
        if calls["n"] <= 3:
            raise RuntimeError("database is locked")
        return [3]

    result = client_loop(search, QUERIES, offset=0, start=0.0, warmup_s=0.05, min_s=0.0,
                         min_n=4, max_s=10.0, clock=lambda: now["t"] / 100)
    assert (result["warmup_queries"], result["warmup_errors"]) == (5, 3)
    assert (result["queries"], result["errors"]) == (4, 0)


def test_client_loop_stamps_its_window_on_the_shared_clock():
    ticks = Ticks(1)
    wall = iter([1000.0, 1007.5])
    result = client_loop(ticks.search, QUERIES, offset=0, start=0.0, warmup_s=0.0,
                         min_s=0.0, min_n=3, max_s=1.0, clock=ticks.clock,
                         stamp=lambda: next(wall))
    assert (result["begin_epoch"], result["end_epoch"]) == (1000.0, 1007.5)


def test_the_cell_minimum_is_shared_by_its_clients():
    assert [client_share(400, n) for n in (1, 2, 3, 16)] == [400, 200, 134, 25]
    result = ThreadClients({"kind": "null"}, 4, QUERIES, k=2).run(0.0, 0.0, 400, 60.0)
    assert [c["queries"] for c in result["clients"]] == [100, 100, 100, 100]


def test_merge_leaves_percentiles_empty_below_their_counts():
    clients = [{"queries": 3, "errors": 0, "failures": {}, "measure_s": 1.0,
                "latencies_ms": [1.0, 2.0, 3.0]},
               {"queries": 3, "errors": 1, "failures": {"X": 1}, "measure_s": 1.0,
                "latencies_ms": [4.0, 5.0, 6.0]}]
    merged = merge(clients)
    assert merged["qps"] == 6.0
    assert merged["p50_ms"] == 3.5
    assert merged["p95_ms"] is None
    assert merged["p99_ms"] is None
    assert merged["n"] == 6
    assert merged["errors"] == 1
    assert merged["failures"] == {"X": 1}
    assert merged["max_ms"] == 6.0


LOW = {"store": "qdrant", "client_kind": "process", "clients": 4, "generator_ratio": 0.01,
       "rpc_ratio": 0.1, "client_cores": 1.0, "thread_over_process": 1.0,
       "bytes_scanned_per_s": None, "copy_gbps": 10.0, "host_busy_cores": 6.0,
       "host_cores": 16, "vm_cores": 2.0, "other_cores": 3.0, "memory_stall": 0.0,
       "io_stall": 0.0, "anon_max_bytes": 1000, "containers_cores": 0.5}
VM = {"mem_bytes": 8_000_000_000}


def label(**changes) -> str:
    return limiter({**LOW, **changes}, VM)[0]


def test_limiter_rules():
    assert label(generator_ratio=0.6) == "generator"
    assert label(rpc_ratio=0.7) == "round trip"
    assert label(store="numpy", rpc_ratio=0.7) == "none saturated (latency-bound)"
    assert label(client_kind="thread", clients=8, client_cores=1.0,
                 thread_over_process=0.5) == "client GIL"
    assert label(client_kind="thread", clients=8, client_cores=3.0,
                 thread_over_process=0.5) != "client GIL"
    assert label(store="numpy", bytes_scanned_per_s=8.5e9) == "memory bandwidth"
    assert label(host_busy_cores=15.0, vm_cores=9.0, client_cores=4.0,
                 other_cores=2.0) == "CPU (server VM)"
    assert label(host_busy_cores=15.0, vm_cores=2.0, client_cores=4.0,
                 other_cores=9.0) == "CPU (other work)"
    assert label(host_busy_cores=15.0, vm_cores=1.1, containers_cores=5.6, client_cores=4.0,
                 other_cores=9.9) == "unknown (VM accounting)"
    assert label(host_busy_cores=15.0, vm_cores=9.0, containers_cores=9.5, client_cores=4.0,
                 other_cores=2.0) == "CPU (server VM)"
    assert label(memory_stall=0.2) == "server memory"
    assert label(anon_max_bytes=7_500_000_000) == "server memory"
    assert label(io_stall=0.15) == "server I/O"
    assert label() == "none saturated (latency-bound)"
    assert limiter({**LOW, "generator_ratio": 0.6}, VM)[1] == {"generator_ratio": 0.6}


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


BUSY = {"other_cores": 9.0, "container_cores": 0.1}
QUIET = {"other_cores": 1.0, "container_cores": 0.1}


def test_quiet_gate_waits_then_passes():
    time = FakeTime()
    samples = iter([BUSY, BUSY] + [QUIET] * 100)
    gate = quiet_gate(lambda: next(samples), time.clock, time.sleep, watch_s=30, poll_s=5,
                      timeout_s=1800, other_cores=4.0, container_cores=0.5)
    assert gate["passed"] is True
    assert gate["skipped"] is False
    assert gate["waited_s"] == 40.0
    assert gate["other_cores"] == 1.0


def test_quiet_gate_records_a_skip_after_the_timeout():
    time = FakeTime()
    gate = quiet_gate(lambda: BUSY, time.clock, time.sleep, watch_s=30, poll_s=5,
                      timeout_s=60, other_cores=4.0, container_cores=0.5)
    assert gate["passed"] is False
    assert gate["skipped"] is True
    assert gate["waited_s"] == 60.0

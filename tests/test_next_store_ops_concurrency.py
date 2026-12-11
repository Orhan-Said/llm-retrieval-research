"""The concurrency benchmark's bookkeeping without a server or a worker process: the
ratios a cell is divided by, the mixed writer's loop and stop, and the writer rate
counted only over the readers' common window."""

from types import SimpleNamespace

import numpy as np
import pytest

from lrr.next.store_ops import run_concurrency
from lrr.next.store_ops.cells import writer_rate
from lrr.next.store_ops.worker import write_loop


def test_round_divides_by_the_null_floor_and_process_rates(monkeypatch):
    rates = {("null", "process"): 1000.0, ("floor", "process"): 400.0,
             ("store", "process"): 100.0, ("store", "thread"): 50.0,
             ("null", "thread"): 200.0}

    def fake_clients(target, kind, n, *_args):
        return {"qps": rates[(target["kind"], kind)], "errors": 0}

    monkeypatch.setattr(run_concurrency, "run_clients", fake_clients)
    monkeypatch.setattr(run_concurrency, "label", lambda row, *_args: row)
    rows: list[dict] = []
    inputs = SimpleNamespace(data=SimpleNamespace(vectors=np.zeros((5, 3), dtype=np.float32)))
    cells = run_concurrency.Round(None, None, {}, inputs,  # type: ignore[arg-type]
                                  rows.append, {"quiet": True}, 2)
    cells.cell({"kind": "null"}, "null", "null", "process", 2)
    cells.cell({"kind": "null"}, "null", "null", "thread", 2)
    cells.cell({"kind": "floor"}, "qdrant", "floor", "process", 2)
    cells.cell({"kind": "store"}, "qdrant", "default", "process", 2)
    cells.cell({"kind": "store"}, "qdrant", "default", "thread", 2)
    cells.cell({"kind": "store"}, "qdrant", "default", "thread", 4)
    null, _, floor, process, thread, lonely = rows
    assert (null["generator_ratio"], null["rpc_ratio"]) == (None, None)
    assert (floor["generator_ratio"], floor["rpc_ratio"]) == (None, None)
    assert process["generator_ratio"] == 0.1
    assert process["rpc_ratio"] == 0.25
    assert process["thread_over_process"] is None
    assert thread["generator_ratio"] == 0.25
    assert thread["rpc_ratio"] is None  # no thread floor cell at 2
    assert thread["thread_over_process"] == 0.5
    assert (lonely["generator_ratio"], lonely["thread_over_process"]) == (None, None)
    assert all(r["round"] == 2 and r["quiet"] is True for r in rows)


def test_write_loop_runs_back_and_forth_until_told_to_stop():
    vectors = np.arange(10, dtype=np.float32).reshape(5, 2)
    calls: list[tuple[list[int], list[float]]] = []
    stamps = iter([1.0, 2.0, 3.0, 4.0])

    def update(ids, rows):
        calls.append((ids.tolist(), rows[:, 0].tolist()))

    result = write_loop(update, np.array([0, 1, 2, 3, 4]), np.array([1, 2, 3, 4, 0]),
                        vectors, batch=2, stop=lambda: len(calls) >= 4,
                        stamp=lambda: next(stamps))
    # forward: rows take the vectors of update_from; back: they get their own again
    assert calls == [([0, 1], [2.0, 4.0]), ([2, 3], [6.0, 8.0]), ([4], [0.0]),
                     ([0, 1], [0.0, 2.0])]
    assert result["commits"] == [[1.0, 2], [2.0, 2], [3.0, 1], [4.0, 2]]
    assert (result["rows_written"], result["rows_tried"], result["errors"]) == (7, 7, 0)


def test_write_loop_counts_a_failed_batch_without_a_commit():
    def update(ids, _rows):
        if ids.tolist() == [2, 3]:
            raise RuntimeError("database is locked")

    done = {"n": 0}

    def stop() -> bool:
        done["n"] += 1
        return done["n"] > 3

    result = write_loop(update, np.array([0, 1, 2, 3]), np.array([1, 0, 3, 2]),
                        np.zeros((4, 2), dtype=np.float32), batch=2, stop=stop,
                        stamp=lambda: 5.0)
    assert result["commits"] == [[5.0, 2], [5.0, 2]]
    assert (result["rows_written"], result["rows_tried"]) == (4, 6)
    assert (result["errors"], result["failures"]) == (1, {"RuntimeError": 1})


def test_writer_rate_counts_only_the_readers_common_window():
    readers = [{"begin_epoch": 10.0, "end_epoch": 16.0},
               {"begin_epoch": 11.0, "end_epoch": 15.0}]
    commits = [[9.0, 32], [10.5, 32], [11.0, 32], [13.0, 32], [15.0, 8], [15.5, 32]]
    rate = writer_rate(commits, readers)
    assert rate["writer_window_s"] == 4.0
    assert rate["writer_rows"] == 72  # at 11.0, 13.0 and 15.0
    assert rate["writer_rows_per_s"] == pytest.approx(18.0)


def test_writer_rate_is_empty_when_the_readers_never_overlapped():
    readers = [{"begin_epoch": 10.0, "end_epoch": 11.0},
               {"begin_epoch": 12.0, "end_epoch": 13.0}]
    assert writer_rate([[10.5, 32]], readers)["writer_rows_per_s"] is None

"""The writes and concurrency tables of store_ops on literal rows: the baseline a mixed
row is compared with, calibration rows that must never be reported, busy rows kept in
their own tables, scaling, and the throughput and phase columns."""

import pytest

from lrr.next.store_ops.summary_ops import (
    concurrency,
    mixed,
    ops_tables,
    writes_phases,
    writes_throughput,
)

A = {"code": "aaaa111111", "commit": "abc1234"}


def cell(**changes):
    return {"kind": "cell", "round": 1, "store": "qdrant", "variant": "default",
            "client_kind": "process", "clients": 4, "sweep": None, "qps": 100.0,
            "p50_ms": 1.0, "p95_ms": 2.0, "p99_ms": None, "queries": 500, "errors": 0,
            "recall": 1.0, "client_cores": 1.0, "vm_cores": 1.0, "other_cores": 1.0,
            "containers_cores": 1.0, "generator_ratio": 0.1, "rpc_ratio": 0.2,
            "thread_over_process": None, "limiter": "none saturated (latency-bound)",
            "load1_end": 3.0, "quiet": True, "size": "XL", **A, **changes}


def mixed_row(**changes):
    return {"kind": "mixed", "round": 1, "store": "qdrant", "variant": "default",
            "journal": None, "consistency": None, "readers": 4, "qps": 50.0, "p95_ms": 9.0,
            "writer_rows_per_s": 300.0, "writer_errors": 0, "errors": 0,
            "updates_seen": 3, "probes": 5, "quiet": True, "size": "XL", **A, **changes}


def test_mixed_alone_is_the_same_variant_in_the_same_round():
    rows = [cell(round=1, p95_ms=10.0), cell(round=1, variant="floor", p95_ms=1.0,
                                              generator_ratio=None, rpc_ratio=None),
            cell(round=2, p95_ms=30.0), cell(round=2, variant="floor", p95_ms=2.0,
                                              generator_ratio=None, rpc_ratio=None),
            cell(round=3, p95_ms=100.0),  # a round with no mixed row
            cell(round=1, p95_ms=500.0, sweep="widest"),
            mixed_row(round=1), mixed_row(round=2)]
    [row] = mixed(rows)
    # round 1 alone 10.0, round 2 alone 30.0; the floor, sweep and round 3 cells stay out
    assert row["reader_p95_ms_alone"] == 20.0
    assert row["rounds_passed"] == 2


def test_mixed_without_a_matching_store_cell_has_no_alone():
    [row] = mixed([cell(round=1, variant="floor", p95_ms=1.0), mixed_row(round=1)])
    assert row["reader_p95_ms_alone"] is None


def test_calibration_rows_are_marked_and_never_reportable():
    rows = [cell(store="null", variant="null", generator_ratio=None, rpc_ratio=None),
            cell(variant="floor", generator_ratio=None, rpc_ratio=None), cell()]
    table = {(r["store"], r["variant"]): r for r in concurrency(rows)}
    assert table[("null", "null")]["calibration"] is True
    assert table[("null", "null")]["reportable"] is False
    assert table[("qdrant", "floor")]["calibration"] is True
    assert table[("qdrant", "floor")]["reportable"] is False
    assert table[("qdrant", "default")]["calibration"] is False
    assert table[("qdrant", "default")]["reportable"] is True


def test_a_store_cell_without_a_generator_ratio_is_not_reportable():
    [row] = concurrency([cell(generator_ratio=None)])
    assert row["reportable"] is False


def test_scaling_divides_by_n_times_the_one_client_rate():
    rows = [cell(clients=1, qps=100.0), cell(clients=4, qps=200.0)]
    table = {r["clients"]: r for r in concurrency(rows)}
    assert table[4]["scaling"] == 0.5
    assert table[1]["scaling"] == 1.0


def test_busy_rows_stay_in_their_own_tables():
    clean = [cell(qps=100.0), mixed_row(qps=40.0)]
    busy = [cell(qps=55.0, quiet=False), mixed_row(qps=11.0, quiet=False)]
    tables = ops_tables([], clean, busy)
    assert [r["qps"] for r in tables["concurrency"]] == [100.0]
    assert [r["qps"] for r in tables["concurrency_busy"]] == [55.0]
    assert [r["reader_qps"] for r in tables["mixed"]] == [40.0]
    assert [r["reader_qps"] for r in tables["mixed_busy"]] == [11.0]
    assert tables["concurrency"][0]["reportable"] is True
    assert tables["concurrency_busy"][0]["reportable"] is False
    assert tables["mixed_busy"][0]["reportable"] is False
    assert tables["writes_phases"] == []


def throughput(rate, calls, **changes):
    return {"kind": "throughput", "store": "numpy", "batch": 32, "rows_per_s": rate,
            "call_ms": calls, "errors": 0, "count": 10, "count_expected": 10,
            "durability": "fsync", "comparable": True, "load1_now": 5.0, **A, **changes}


def test_writes_throughput_medians_and_pooled_call_times():
    rows = [throughput(100.0, [1.0, 3.0]), throughput(300.0, [2.0], load1_now=9.0),
            throughput(200.0, [4.0], count=9, errors=2)]
    [row] = writes_throughput(rows)
    assert (row["rows_per_s"], row["rows_per_s_min"], row["rows_per_s_max"]) == (
        200.0, 100.0, 300.0)
    assert row["call_p50_ms"] == 2.5  # median of 1, 2, 3, 4
    assert row["call_p95_ms"] is None  # 4 calls, below the count for a p95
    assert (row["errors"], row["count_ok"], row["repeats"]) == (2, False, 3)
    assert (row["load1_min"], row["load1_max"]) == (5.0, 9.0)


def phase(repeat, recall, ghosts, lookup_ghosts):
    return {"kind": "phase", "store": "qdrant", "repeat": repeat, "phase": "deleted",
            "recall_per_query": recall, "filtered_recall_per_query": [1.0, 0.0],
            "filtered_violations": 1, "new_row_recall": None, "lookup_ok": 98,
            "exact_ok": 100, "approx_ok": 97 + repeat, "visible_n": 100, "ghosts": ghosts,
            "lookup_ghosts": lookup_ghosts, "count": 270, "count_expected": 270,
            "latencies_ms": [1.0, 2.0, 3.0], "write_s": 1.0, "maintain_s": None,
            "build_s": None, "info": {"segments": 4}, "plan": {}, "errors": 0,
            "load1_now": 4.0, **A}


def test_writes_phases_adds_search_and_lookup_ghosts():
    [row] = writes_phases([phase(0, [1.0, 0.5], 2, 3), phase(1, [0.5, 0.5], 1, 0)])
    assert row["ghosts"] == 6
    assert row["recall"] == 0.625  # median of the two repeats' means, 0.75 and 0.5
    assert (row["recall_min"], row["recall_max"]) == (0.5, 0.75)
    assert row["filtered_recall"] == 0.5
    assert row["filtered_violations"] == 2
    assert (row["lookup_ok"], row["approx_ok"]) == (98, 97)  # the worst repeat
    assert row["p50_ms"] == 2.0
    assert row["segments"] == 4
    assert row["count_ok"] is True


def test_mixed_reportable_needs_quiet_and_no_errors():
    rows = [cell(), mixed_row(), mixed_row(round=2, errors=1)]
    [row] = mixed(rows)
    assert row["reportable"] is False
    [row] = mixed([cell(), mixed_row()])
    assert row["reportable"] is True
    assert row["writer_rows_per_s"] == pytest.approx(300.0)


def test_r2b_lines_evidence_up_with_answerable_questions_only():
    from types import SimpleNamespace

    from lrr.next.store_ops.reproduce import per_question

    inputs = SimpleNamespace(ids=["q1", "q2", "q3"], evidence=[[["a"]], [], [["b"]]])
    new = [{"store": "numpy", "variant": "masked", "filter": "none", "build": 0,
            "recall_per_query": [1.0, 0.5, 1.0], "evidence_per_query": [1.0, 0.0]}]
    published = [{"id": "q1", "recall": 1.0, "evidence": 1.0, **A},
                 {"id": "q2", "recall": 0.5, "evidence": None, **A},
                 {"id": "q3", "recall": 1.0, "evidence": 0.0, **A}]
    [row] = per_question(new, {"numpy": published}, inputs, A)  # type: ignore[arg-type]
    assert (row["check"], row["store"], row["compared"], row["equal"]) == ("R2b", "numpy", 3, 3)
    assert row["reproduces"] is True
    shifted = [{**published[2], "evidence": 1.0}, *published[:2]]
    [row] = per_question(new, {"numpy": shifted}, inputs, A)  # type: ignore[arg-type]
    assert (row["differing"], row["reproduces"]) == ("q3", False)

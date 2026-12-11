"""The summary tables of store_ops: medians over builds, the plan condition on the
pgvector iterative-scan pairs, one code version per table, and which concurrency rows
may be reported."""

import pytest

from lrr.next.store_ops.summary_filtered import filtered, filtered_pairs, filtered_tables
from lrr.next.store_ops.summary_ops import concurrency, ops_tables, writes_pairs

A = {"code": "aaaa111111", "commit": "abc1234"}
B = {"code": "bbbb222222", "commit": "def5678"}


def check(store, variant, filter_, build, recall, short=0, plan=None, **extra):
    return {"kind": "check", "store": store, "variant": variant, "filter": filter_,
            "build": build, "recall_per_query": recall, "evidence_per_query": None,
            "returned_per_query": [10] * len(recall), "violations": 0, "short": short,
            "errors": 0, "order_violations": 0, "paths": {}, "plan": plan or {},
            "size": "XL", **A, **extra}


META = {"kind": "filter_meta", "filter": "scope1", "family": "scope", "selectivity": 0.0125,
        "lift": 2.8, "evidence_exact": 0.6, "size": "XL", **A}


def test_filtered_summary_medians_over_builds():
    rows = [META] + [check("qdrant", "indexed", "scope1", b, [r, r], short=s)
                     for b, (r, s) in enumerate([(0.6, 5), (0.7, 7), (0.8, 9)])]
    [row] = [r for r in filtered(rows) if r["filter"] == "scope1"]
    assert (row["recall"], row["recall_min"], row["recall_max"]) == pytest.approx(
        (0.7, 0.6, 0.8))
    assert (row["short_queries"], row["short_queries_max"]) == (7, 9)
    assert (row["builds"], row["n"]) == (3, 2)
    assert (row["selectivity"], row["lift"]) == (0.0125, 2.8)
    assert row["code"] == A["code"]


SEQ = {"nodes": ["Limit", "->  Seq Scan on ops_filter_hnsw"], "uses_hnsw": False}
HNSW = {"nodes": ["Limit", "->  Index Scan using ops_filter_hnsw_hnsw"], "uses_hnsw": True}


def test_pgvector_pair_needs_hnsw_in_both_plans():
    rows = [check("pgvector-hnsw", "off", "scope1", 0, [0.2, 0.4], plan=SEQ),
            check("pgvector-hnsw", "strict", "scope1", 0, [1.0, 1.0], plan=HNSW)]
    [pair] = [p for p in filtered_pairs(rows) if p["a"] == "off" and p["measure"] == "recall"]
    assert pair["status"] == "planner chose another path"
    rows[0] = check("pgvector-hnsw", "off", "scope1", 0, [0.2, 0.4], plan=HNSW)
    [pair] = [p for p in filtered_pairs(rows) if p["a"] == "off" and p["measure"] == "recall"]
    assert pair["status"] == "ok"
    assert pair["diff"] == pytest.approx(-0.7)
    assert pair["builds_agree"] is True


def test_summary_refuses_mixed_code():
    rows = [check("numpy", "masked", "scope1", 0, [1.0]),
            {**check("numpy", "masked", "scope1", 1, [1.0]), **B}]
    with pytest.raises(ValueError):
        filtered_tables(rows)


def test_tables_take_their_stamp_from_their_own_file():
    tables_a = filtered_tables([META, check("numpy", "masked", "scope1", 0, [1.0])])
    phase = {"kind": "phase", "store": "numpy", "repeat": 0, "phase": "base",
             "recall_per_query": [1.0], "filtered_recall_per_query": [1.0],
             "filtered_violations": 0, "new_row_recall": None, "lookup_ok": None,
             "exact_ok": None, "approx_ok": None, "visible_n": 0, "ghosts": 0, "count": 5,
             "count_expected": 5, "latencies_ms": [1.0], "write_s": 0.0, "maintain_s": 0.0,
             "info": {}, "size": "XL", **B}
    tables_b = ops_tables([phase], [], [])
    assert tables_a["filtered"][0]["code"] == A["code"]
    assert tables_b["writes_phases"][0]["code"] == B["code"]


def cell(**changes):
    return {"kind": "cell", "round": 1, "store": "qdrant", "variant": "default",
            "client_kind": "process", "clients": 16, "qps": 100.0, "p50_ms": 1.0, "p95_ms": 2.0,
            "p99_ms": None, "queries": 500, "errors": 0, "recall": 1.0, "client_cores": 1.0,
            "vm_cores": 1.0, "other_cores": 1.0, "generator_ratio": 0.1, "rpc_ratio": 0.2,
            "thread_over_process": None, "limiter": "none saturated (latency-bound)",
            "load1_end": 3.0, "quiet": True, "size": "XL", **A, **changes}


def test_concurrency_rows_marked_busy_are_not_reportable():
    [busy] = concurrency([cell(quiet=False)])
    assert busy["reportable"] is False
    [generator] = concurrency([cell(generator_ratio=0.6)])
    assert generator["reportable"] is False
    [clean] = concurrency([cell(), cell(round=2, qps=120.0)])
    assert clean["reportable"] is True
    assert (clean["qps"], clean["qps_min"], clean["qps_max"]) == (110.0, 100.0, 120.0)
    assert clean["rounds_passed"] == 2


def test_writes_pairs_need_every_repeat_inside_the_margin():
    def phase(name, repeat, recall):
        return {"kind": "phase", "store": "qdrant", "repeat": repeat, "phase": name,
                "recall_per_query": recall, "filtered_recall_per_query": recall, **A}

    same = [1.0, 0.9, 0.8, 1.0] * 50
    rows = [phase(p, r, same) for r in range(2) for p in ("deleted_maintained", "rebuilt")]
    pairs = [p for p in writes_pairs(rows) if p["measure"] == "unfiltered"]
    assert [p["diff"] for p in pairs] == [0.0, 0.0]
    assert all(p["equivalent_all_repeats"] for p in pairs)

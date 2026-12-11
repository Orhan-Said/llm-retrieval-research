"""Reading EXPLAIN's JSON and the limiter rule of the design."""

import pytest

from lrr.next.pg_bm25 import explain

HYBRID = {"Execution Time": 10.0, "Planning Time": 1.5, "Plan": {
    "Node Type": "Sort", "Shared Hit Blocks": 120, "Shared Read Blocks": 3,
    "Actual Total Time": 9.5, "Actual Loops": 1, "Plans": [
        {"Node Type": "Subquery Scan", "Alias": "lex", "Actual Total Time": 2.0,
         "Actual Loops": 1, "Plans": [
             {"Node Type": "Index Scan", "Index Name": "pgbm25_x_bm25",
              "Relation Name": "pgbm25_x", "Actual Total Time": 1.8, "Actual Loops": 1}]},
        {"Node Type": "Subquery Scan", "Alias": "vec", "Actual Total Time": 7.0,
         "Actual Loops": 1, "Plans": [
             {"Node Type": "Gather Merge", "Workers Launched": 2, "Actual Total Time": 6.9,
              "Actual Loops": 1, "Plans": [
                  {"Node Type": "Seq Scan", "Relation Name": "pgbm25_x",
                   "Actual Total Time": 2.0, "Actual Loops": 3}]}]}]}}


def test_a_hybrid_plan_gives_the_share_of_each_part():
    row = explain.summarise_plan(HYBRID, "pgbm25_x", hybrid=True)
    assert row["execution_ms"] == 10.0
    assert row["planning_ms"] == 1.5
    assert row["shared_hit"] == 120
    assert row["read_outside_shared"] == 3
    assert row["workers_launched"] == 2
    assert row["index_node"] == "Index Scan using pgbm25_x_bm25"
    assert row["bm25_share"] == pytest.approx(0.2)
    assert row["vector_share"] == pytest.approx(0.7)
    assert explain.uses_index(HYBRID["Plan"], "pgbm25_x_bm25")
    assert not explain.uses_index(HYBRID["Plan"], "pgbm25_x_hnsw")


def test_a_keyword_plan_takes_the_scan_of_its_table_as_the_bm25_part():
    row = explain.summarise_plan(HYBRID, "pgbm25_x", hybrid=False)
    assert row["bm25_share"] == pytest.approx(0.18)
    assert row["vector_share"] == 0.0


def test_a_paradedb_scan_counts_as_reading_its_index():
    plan = {"Node Type": "Limit", "Plans": [
        {"Node Type": "Custom Scan", "Custom Plan Provider": "ParadeDB Base Scan"}]}
    assert explain.index_nodes(plan) == ["Custom Scan (ParadeDB Base Scan)"]
    assert explain.uses_index(plan, "pgbm25_paradedb_bm25")


def test_the_limiter_follows_the_designs_order():
    assert explain.limiter(2.0, 1.2, 0.5, 0.9, 0.0, 0) == "round trip"
    assert explain.limiter(10.0, 1.0, 8.0, 0.6, 0.3, 0) == "BM25 part"
    assert explain.limiter(10.0, 1.0, 8.0, 0.2, 0.7, 2) == "vector scan (2 workers)"
    assert explain.limiter(10.0, 1.0, 3.0, 0.2, 0.3, 0) == "client and protocol"
    assert explain.limiter(10.0, 1.0, 8.0, 0.4, 0.4, 0) == "no single part"

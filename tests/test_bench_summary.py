import csv
import json
from pathlib import Path

import pytest

from lrr.bench import summary
from lrr.store import append_row

STAMP = {"format": 2, "code": "c0de", "commit": "abc1234"}


def put(path, row):
    """Append a row as the current harness writes it: every row carries the format and
    the code that wrote it, and every build row the readings taken before and right
    after the build. Fields given in `row` win over these defaults."""
    built = {"load1_before": 0.5, "info_first": {}, "bytes_first": row.get("bytes")}
    append_row(path, {**STAMP, **(built if row.get("kind") == "build" else {}), **row})


def write_raw(path, recalls=(0.7, 0.9, 0.8)):
    base = {"size": "T", "rows": 300, "store": "fake"}
    # Three builds of the same index do not find the same neighbours: 0.7, 0.9 and 0.8
    # unless a test gives others.
    for repeat, (seconds, found) in enumerate(zip([2.0, 1.0, 9.0], recalls, strict=True)):
        put(path, {**base, "kind": "build", "repeat": repeat, "build_s": seconds,
                          "bytes": {"allocated": 3_000_000, "apparent": 1_500_000},
                          "info": {"index": "pretend"}, "quality": {"fast": found},
                          "task_quality": {"fast": found / 2},
                          "errors": {"fast": 1}, "load1": 4.0 + repeat})
    # The rounds all query the last build, so they repeat its 0.8.
    for i, times in enumerate([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], start=1):
        put(path, {**base, "kind": "latency", "variant": "fast", "round": i,
                          "latencies_ms": times, "quality": 0.8, "min_quality": 0.4,
                          "task_quality": 0.4, "errors": i - 1, "failures": {}, "load1": 10.0})
        # a no-op round trip: medians 0.7, 1.7 and 2.7 ms in the three rounds
        put(path, {**base, "kind": "floor", "round": i,
                          "latencies_ms": [i - 0.5, i - 0.3, i - 0.1], "load1": 10.0})


def test_a_summary_row_is_the_median_with_the_spread_beside_it(tmp_path):
    write_raw(tmp_path / "vectors__T.jsonl")
    (row,) = summary.summarise_file(tmp_path / "vectors__T.jsonl")
    assert (row["kind"], row["size"], row["store"], row["variant"]) == (
        "vectors", "T", "fake", "fast")
    assert (row["builds"], row["build_s"], row["build_s_min"], row["build_s_max"]) == (
        3, 2.0, 1.0, 9.0)
    assert (row["allocated_mb"], row["apparent_mb"]) == (3.0, 1.5)
    # per-round medians are 2, 5 and 8 ms
    assert (row["rounds"], row["p50_ms"], row["p50_ms_min"], row["p50_ms_max"]) == (3, 5.0, 2.0, 8.0)
    assert row["queries_per_round"] == 3
    assert (row["floor_p50_ms"], row["floor_p50_ms_min"]) == (1.7, 0.7)
    # recall is summarised over the builds, not over rounds that share one build
    assert (row["quality"], row["quality_min"], row["quality_max"]) == (0.8, 0.7, 0.9)
    assert (row["task_quality"], row["task_quality_min"], row["task_quality_max"]) == (
        0.4, 0.35, 0.45)
    assert row["worst_query_quality"] == 0.4
    assert row["errors"] == (0 + 1 + 2) + 3  # three rounds, plus one per build
    assert (row["load1_min"], row["load1_max"]) == (4.0, 10.0)
    assert row["index"] == "pretend"


@pytest.mark.parametrize(("recalls", "timed"), [((0.5, 0.9, 0.7), 0.7),
                                                ((0.5, 0.7, 0.9), 0.9)])
def test_the_recall_of_the_timed_build_sits_beside_the_median(tmp_path, recalls, timed):
    # The rounds time the last build only, so its recall is the one that goes with p50.
    write_raw(tmp_path / "vectors__T.jsonl", recalls)
    (row,) = summary.summarise_file(tmp_path / "vectors__T.jsonl")
    assert (row["quality"], row["quality_timed"]) == (0.7, timed)
    # task quality is half the recall in the toy file: 0.25, 0.45, 0.35 or 0.25, 0.35, 0.45
    assert (row["task_quality"], row["task_quality_timed"]) == (0.35, timed / 2)


def test_a_setting_the_last_build_did_not_score_has_no_timed_recall(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    base = {"size": "T", "rows": 5, "store": "s", "kind": "build", "build_s": 1.0,
            "bytes": {"allocated": 0, "apparent": 0}, "info": {}, "load1": 1.0}
    put(path, {**base, "repeat": 0, "quality": {"a": 0.6, "b": 0.8},
               "task_quality": {"a": 0.3, "b": 0.4}, "errors": {"a": 0, "b": 0}})
    # the last build scored b with no recall and left it out of task quality
    put(path, {**base, "repeat": 1, "quality": {"a": 2 / 3, "b": None},
               "task_quality": {"a": 0.2}, "errors": {"a": 0, "b": 0}})
    a, b = summary.summarise_file(path)
    assert (a["quality"], a["quality_timed"], a["task_quality"], a["task_quality_timed"]) == (
        0.6333, 0.6667, 0.25, 0.2)
    assert (b["quality"], b["quality_timed"], b["task_quality"], b["task_quality_timed"]) == (
        0.8, None, 0.4, None)


def test_the_timed_recall_columns_follow_the_highest_and_are_empty_when_missing(
        tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    monkeypatch.setattr(summary, "SIZES", ("T",))
    path = tmp_path / "raw" / "vectors__T.jsonl"
    for repeat, found in enumerate([0.5, None]):
        put(path, {"size": "T", "rows": 5, "store": "s", "kind": "build", "repeat": repeat,
                   "build_s": 1.0, "bytes": {"allocated": 0, "apparent": 0}, "info": {},
                   "quality": {"a": found}, "task_quality": {"a": found},
                   "errors": {"a": 0}, "load1": 1.0})
    written = summary.write("vectors")
    assert written is not None
    with written.open(newline="") as f:
        (row,) = list(csv.DictReader(f))
    assert list(row)[list(row).index("quality_max") + 1] == "quality_timed"
    assert list(row)[list(row).index("task_quality_max") + 1] == "task_quality_timed"
    assert (row["quality"], row["quality_timed"]) == ("0.5", "")
    assert (row["task_quality"], row["task_quality_timed"]) == ("0.5", "")


def test_a_build_only_file_still_gives_a_row_per_setting(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    put(path, {"size": "T", "rows": 5, "store": "fake", "kind": "build", "repeat": 0,
                      "build_s": 1.5, "bytes": {"allocated": 0, "apparent": 0}, "info": {},
                      "quality": {"a": 1.0, "b": 0.5}, "errors": {"a": 0, "b": 0}, "load1": 1.0})
    rows = summary.summarise_file(path)
    assert [(r["variant"], r["rounds"], r["p50_ms"]) for r in rows] == [("a", 0, None),
                                                                        ("b", 0, None)]


def test_the_csv_has_every_column_and_sizes_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    monkeypatch.setattr(summary, "SIZES", ("T", "U"))
    write_raw(tmp_path / "raw" / "vectors__U.jsonl")
    write_raw(tmp_path / "raw" / "vectors__T.jsonl")
    path = summary.write("vectors")
    assert path == tmp_path / "summary" / "bench_vectors.csv"
    assert path is not None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["size"] for r in rows] == ["T", "U"]
    assert tuple(rows[0]) == summary.COLUMNS
    assert rows[0]["p50_ms"] == "5.0"
    assert summary.write("graph") is None


def qdrant_build(repeat: int, first: int, settled: int, segments: tuple[int, int]) -> dict:
    return {"size": "T", "rows": 5, "store": "qdrant", "kind": "build", "repeat": repeat,
            "build_s": 1.0, "quality": {"default": 1.0}, "errors": {"default": 0},
            "load1": 1.0,
            "info_first": {"status": "green", "segments": segments[0], "indexed_vectors": 5},
            "info": {"status": "green", "segments": segments[1], "indexed_vectors": 5,
                     "size_scope": "collection folder"},
            "bytes_first": {"allocated": first, "apparent": first},
            "bytes": {"allocated": settled, "apparent": settled, "segments_allocated": settled - 1_000_000,
                      "wal_allocated": 1_000_000, "settle_wait_s": 6.0}}


def test_first_and_settled_sizes_are_medians_over_the_builds_with_the_largest_first(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    for repeat, (first, settled) in enumerate([(9_000_000, 3_000_000), (7_000_000, 3_200_000),
                                               (8_000_000, 2_900_000)]):
        put(path, qdrant_build(repeat, first, settled, (4, 4)))
    (row,) = summary.summarise_file(path)
    assert (row["allocated_mb"], row["apparent_mb"]) == (3.0, 3.0)
    assert (row["allocated_first_mb"], row["allocated_first_max_mb"]) == (8.0, 9.0)
    assert (row["segments_mb"], row["wal_mb"]) == (2.0, 1.0)
    assert row["txlog_mb"] is None
    assert row["info_changed"] is False
    assert row["size_scope"] == "collection folder"
    assert row["index"] == "status green, 4 segments, 5 vectors indexed"


def test_a_segment_count_that_changes_while_settling_is_flagged(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    put(path, qdrant_build(0, 9_000_000, 3_000_000, (4, 4)))
    put(path, qdrant_build(1, 9_000_000, 3_000_000, (6, 4)))
    (row,) = summary.summarise_file(path)
    assert row["info_changed"] is True


def test_neo4j_transaction_logs_are_kept_beside_the_store_files(tmp_path):
    path = tmp_path / "graph__T.jsonl"
    for repeat, logs in enumerate([269_000_000, 270_000_000, 268_000_000]):
        put(path, {"size": "T", "notes": 9, "parse_s": [11.5], "store": "neo4j",
                          "kind": "build", "repeat": repeat, "build_s": 3.0,
                          "quality": {"hop1": 1.0}, "errors": {"hop1": 0}, "load1": 1.0,
                          "info": {"index": "unique constraint on Note.title"},
                          "bytes": {"allocated": 3_900_000 + repeat * 10_000_000,
                                    "apparent": 3_000_000, "transaction_logs_allocated": logs}})
    (row,) = summary.summarise_file(path)
    assert (row["allocated_mb"], row["txlog_mb"]) == (13.9, 269.0)
    # Changed with the format-2 stamp: the parse time is always a list now; one
    # reading is its own median and range.
    assert (row["parse_s"], row["parse_s_min"], row["parse_s_max"]) == (11.5, 11.5, 11.5)
    assert row["index"] == "unique constraint on Note.title"


def test_each_pgvector_setting_shows_the_plan_recorded_for_it(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    plans = {"ef40": ["Limit  (cost=1.00..2.00 rows=10 width=12)",
                      "->  Index Scan using pgvector_hnsw_hnsw on pgvector_hnsw  (cost=1.00..9",
                      "Order By: (embedding <#> $1)"],
             "ef1000": ["Limit  (cost=5.00..6.00 rows=10 width=12)",
                        "->  Sort  (cost=5.00..6.00 rows=430 width=12)",
                        "->  Seq Scan on pgvector_hnsw  (cost=0.00..4.00 rows=430 width=12)"]}
    put(path, {"size": "T", "rows": 5, "store": "pgvector-hnsw", "kind": "build",
                      "repeat": 0, "build_s": 1.0, "quality": {"ef40": 0.7, "ef1000": 1.0},
                      "errors": {"ef40": 0, "ef1000": 0}, "load1": 1.0,
                      "bytes": {"allocated": 1, "apparent": 1}, "info": {"plans": plans}})
    ef40, ef1000 = summary.summarise_file(path)
    assert ef40["index"] == "Limit > Index Scan using pgvector_hnsw_hnsw on pgvector_hnsw"
    assert ef1000["index"] == "Limit > Sort > Seq Scan on pgvector_hnsw"


def test_queries_that_raised_leave_latency_short_and_are_counted_in_errors(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    base = {"size": "T", "rows": 300, "queries": 3, "store": "flaky"}
    # one of the three queries raised in each check: scored 0, so recall is 2/3
    put(path, {**base, "kind": "build", "repeat": 0, "build_s": 1.0,
                      "bytes": {"allocated": 0, "apparent": 0}, "info": {},
                      "quality": {"a": 2 / 3}, "errors": {"a": 1}, "load1": 1.0})
    for i, times in enumerate([[1.0, 3.0], [2.0, 6.0]], start=1):
        put(path, {**base, "kind": "latency", "variant": "a", "round": i,
                          "latencies_ms": times, "quality": 2 / 3, "min_quality": 0.0,
                          "task_quality": None, "errors": 1,
                          "failures": {"TimeoutError": 1}, "load1": 1.0})
    (row,) = summary.summarise_file(path)
    assert row["queries_per_round"] == 3  # queries issued, not latencies kept
    assert (row["p50_ms"], row["p50_ms_min"], row["p50_ms_max"]) == (3.0, 2.0, 4.0)
    assert row["errors"] == 3  # one per round and one in the build's check
    assert (row["quality"], row["worst_query_quality"]) == (0.6667, 0.0)
    # the latency columns cover the answered queries only, and say so
    assert (row["raised"], row["latencies_per_round_min"]) == (2, 2)


def test_a_store_whose_every_query_answered_shows_none_raised(tmp_path):
    write_raw(tmp_path / "vectors__T.jsonl")
    (row,) = summary.summarise_file(tmp_path / "vectors__T.jsonl")
    assert (row["raised"], row["latencies_per_round_min"]) == (0, 3)


def test_parse_time_is_the_median_of_its_repeats_with_the_range(tmp_path):
    path = tmp_path / "graph__T.jsonl"
    put(path, {"size": "T", "notes": 9, "parse_s": [11.0, 13.0, 12.0],
                      "store": "neo4j", "kind": "build", "repeat": 0, "build_s": 3.0,
                      "quality": {"hop1": 1.0}, "errors": {"hop1": 0}, "load1": 1.0,
                      "info": {}, "bytes": {"allocated": 1, "apparent": 1}})
    (row,) = summary.summarise_file(path)
    assert (row["parse_s"], row["parse_s_min"], row["parse_s_max"]) == (12.0, 11.0, 13.0)


def write_probe(path):
    base = {"size": "T", "store": "qdrant-hnsw", "variant": "default", "n": 180, "seed": 7,
            "held_out": 180, "held_out_hash": "abc", "in_index_hash": "def",
            "indexed_rows": 900}
    # Three builds: recall on questions 0.5, 0.7 and 0.6; segments 8, 8 and 7, and
    # the third build's segments merged to 6 while it was being queried.
    for build, (found, evid, segments, after) in enumerate(
            [(0.5, 0.3, 8, 8), (0.7, 0.4, 8, 8), (0.6, 0.2, 7, 6)]):
        common = {**base, "build": build, "segments": segments, "segments_after": after}
        put(path, {**common, "queries": "questions", "recall@10": found,
                          "queries_with_full_recall": 30 + build, "errors": build,
                          "evidence_recall@10": evid, "evidence_recall@10_exact": 0.45})
        put(path, {**common, "queries": "held-out chunks", "recall@10": found + 0.2,
                          "queries_with_full_recall": 100, "errors": 0})


def test_the_probe_summary_is_the_median_over_builds_with_the_range(tmp_path):
    path = tmp_path / "ann_probe__T.jsonl"
    write_probe(path)
    questions, held_out = summary.summarise_probe(path)
    assert {k: questions[k] for k in summary.PROBE_COLUMNS} == {
        "size": "T", "store": "qdrant-hnsw", "variant": "default", "queries": "questions",
        "builds": 3, "n": 180, "recall@10": 0.6, "recall@10_min": 0.5, "recall@10_max": 0.7,
        "queries_with_full_recall": 31, "evidence_recall@10": 0.3,
        "evidence_recall@10_min": 0.2, "evidence_recall@10_max": 0.4,
        "evidence_recall@10_exact": 0.45, "segments_min": 6, "segments_max": 8,
        "segments_seen": "6 7 8", "errors": 3, "seed": 7, "held_out_hash": "abc",
        "code": "c0de", "commit": "abc1234"}  # code and commit added with the format-2 stamp
    assert (held_out["queries"], held_out["recall@10"], held_out["recall@10_min"],
            held_out["recall@10_max"]) == ("held-out chunks", 0.8, 0.7, 0.9)
    # evidence recall is defined for questions only
    assert (held_out["evidence_recall@10"], held_out["evidence_recall@10_exact"]) == (None, None)


def test_the_probe_table_is_written_beside_the_benchmark_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "out")
    write_probe(tmp_path / "raw" / "ann_probe__S.jsonl")
    path = summary.write_probe()
    assert path == tmp_path / "out" / "ann_probe.csv"
    with (tmp_path / "out" / "ann_probe.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == summary.PROBE_COLUMNS
    assert [(r["queries"], r["recall@10"], r["segments_seen"]) for r in rows] == [
        ("questions", "0.6", "6 7 8"), ("held-out chunks", "0.8", "6 7 8")]


def test_a_file_from_before_the_format_2_stamp_is_refused_by_name(tmp_path):
    write_raw(tmp_path / "new.jsonl")
    path = tmp_path / "vectors__XL.jsonl"
    for line in (tmp_path / "new.jsonl").read_text().splitlines():
        # the same rows as written before the stamp: no format, code or commit
        append_row(path, {k: v for k, v in json.loads(line).items() if k not in STAMP})
    with pytest.raises(ValueError, match=r"vectors__XL\.jsonl.*format 2.*delete it or rerun "
                                         r"size XL"):
        summary.summarise_file(path)


def test_a_file_without_the_code_that_wrote_it_is_refused(tmp_path):
    path = tmp_path / "graph__S.jsonl"
    append_row(path, {"format": 2, "commit": "abc1234", "size": "S", "notes": 9,
                      "store": "memory", "kind": "floor", "round": 1, "latencies_ms": [1.0],
                      "load1": 1.0})
    with pytest.raises(ValueError, match=r"graph__S\.jsonl.*delete it or rerun size S"):
        summary.summarise_file(path)


def test_an_old_probe_file_is_refused_by_name(tmp_path):
    path = tmp_path / "ann_probe__XL.jsonl"
    append_row(path, {"size": "XL", "store": "pgvector-hnsw", "variant": "ef40",
                      "queries": "corpus chunks", "recall@10": 0.9422,
                      "queries_with_full_recall": 155, "n": 180, "load1": 1.0})
    with pytest.raises(ValueError, match=r"ann_probe__XL\.jsonl.*delete it or rerun size XL"):
        summary.summarise_probe(path)


@pytest.mark.parametrize("field", ["seed", "errors", "held_out_hash", "segments_after"])
def test_the_probe_summary_has_no_default_for_a_field_every_probe_row_carries(tmp_path, field):
    # The probe has written these on every row since row format 2, so a row without
    # one is damaged, not old: it must not turn into a seed of None or zero errors.
    whole = tmp_path / "whole.jsonl"
    write_probe(whole)
    path = tmp_path / "ann_probe__T.jsonl"
    for line in whole.read_text().splitlines():
        append_row(path, {k: v for k, v in json.loads(line).items() if k != field})
    with pytest.raises(KeyError, match=field):
        summary.summarise_probe(path)


def test_every_row_names_the_code_and_commit_of_its_file(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    monkeypatch.setattr(summary, "SIZES", ("T", "U"))
    write_raw(tmp_path / "raw" / "vectors__T.jsonl")
    for row in [json.loads(line) for line in
                (tmp_path / "raw" / "vectors__T.jsonl").read_text().splitlines()]:
        # same code, later commit: a commit that changed only the docs
        append_row(tmp_path / "raw" / "vectors__U.jsonl", {**row, "commit": "def5678"})
    path = summary.write("vectors")
    assert path is not None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["size"], r["code"], r["commit"]) for r in rows] == [
        ("T", "c0de", "abc1234"), ("U", "c0de", "def5678")]


def test_sizes_written_by_different_code_are_not_combined(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    monkeypatch.setattr(summary, "SIZES", ("T", "U"))
    write_raw(tmp_path / "raw" / "vectors__T.jsonl")
    for row in [json.loads(line) for line in
                (tmp_path / "raw" / "vectors__T.jsonl").read_text().splitlines()]:
        append_row(tmp_path / "raw" / "vectors__U.jsonl", {**row, "code": "beef"})
    with pytest.raises(ValueError, match=r"vectors__T\.jsonl.*c0de.*vectors__U\.jsonl.*beef"):
        summary.write("vectors")
    assert not (tmp_path / "summary" / "bench_vectors.csv").exists()


def test_probe_sizes_written_by_different_code_are_not_combined(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "out")
    write_probe(tmp_path / "raw" / "ann_probe__S.jsonl")
    for row in [json.loads(line) for line in
                (tmp_path / "raw" / "ann_probe__S.jsonl").read_text().splitlines()]:
        append_row(tmp_path / "raw" / "ann_probe__XL.jsonl", {**row, "code": "beef"})
    with pytest.raises(ValueError, match=r"ann_probe__S\.jsonl.*c0de.*ann_probe__XL\.jsonl.*beef"):
        summary.write_probe()


def test_a_kind_with_no_rows_removes_its_stale_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    stale = tmp_path / "summary" / "bench_graph.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("kind,size\ngraph,S\n")
    probe = tmp_path / "summary" / "ann_probe.csv"
    probe.write_text("size\nS\n")
    assert summary.write("graph") is None
    assert summary.write_probe() is None
    assert not stale.exists() and not probe.exists()
    out = capsys.readouterr().out
    assert f"removed the stale {stale}" in out
    assert f"removed the stale {probe}" in out
    assert summary.write("lexical") is None  # nothing to remove: no message
    assert "lexical" not in capsys.readouterr().out


def test_the_order_of_settings_in_the_rounds_does_not_change_the_table(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    put(path, {"size": "T", "rows": 5, "queries": 1, "store": "s", "kind": "build",
               "repeat": 0, "build_s": 1.0, "bytes": {"allocated": 0, "apparent": 0},
               "info": {}, "quality": {"a": 1.0, "b": 0.5}, "errors": {"a": 0, "b": 0},
               "load1": 1.0})
    # the harness rotates the settings: round 1 asks b first, round 2 asks a first
    for round_, order in [(1, "ba"), (2, "ab")]:
        for variant in order:
            put(path, {"size": "T", "queries": 1, "store": "s", "kind": "latency",
                       "variant": variant, "round": round_,
                       "latencies_ms": [10.0 if variant == "a" else 20.0 * round_],
                       "quality": 0.0, "min_quality": 0.0, "task_quality": None, "errors": 0,
                       "failures": {}, "load1": 1.0})
    rows = summary.summarise_file(path)
    assert [(r["variant"], r["p50_ms"], r["p50_ms_min"], r["p50_ms_max"], r["quality"])
            for r in rows] == [("a", 10.0, 10.0, 10.0, 1.0), ("b", 30.0, 20.0, 40.0, 0.5)]


def test_the_build_rows_carry_the_highest_load_read_before_a_build(tmp_path):
    path = tmp_path / "vectors__T.jsonl"
    write_raw(path)
    for repeat, before in enumerate([0.5, 6.25, 2.0]):
        put(path, {"size": "T", "rows": 300, "store": "other", "kind": "build",
                   "repeat": repeat, "build_s": 1.0, "load1_before": before, "load1": 1.0,
                   "bytes": {"allocated": 0, "apparent": 0}, "info": {},
                   "quality": {"a": 1.0}, "errors": {"a": 0}})
    fake, other = summary.summarise_file(path)
    assert (fake["load1_build_max"], other["load1_build_max"]) == (0.5, 6.25)
    assert "load1_build_max" in summary.COLUMNS


def test_a_file_that_names_two_commits_of_one_code_joins_them_like_the_other_summaries():
    # lrr.summary joins several values with "|"; the report splits on it.
    records = [{"code": "c0de", "commit": "abc1234"}, {"code": "c0de", "commit": "def5678"},
               {"code": "c0de", "commit": "abc1234"}]
    assert summary._stamp(Path("vectors__T.jsonl"), records) == {
        "code": "c0de", "commit": "abc1234|def5678"}

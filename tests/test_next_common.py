"""The shared helpers of the follow-up experiments: where rows and tables go, what a
row must say about the code that wrote it, and how a re-run is held against the
published rows."""

import json

import pytest

from lrr import stats
from lrr.next import common

V1 = {"code": "aaaa111111", "commit": "abc1234"}
V2 = {"code": "bbbb222222", "commit": "def5678"}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    monkeypatch.setattr(common, "PUBLISHED_RETRIEVAL", tmp_path / "raw" / "retrieval")
    return tmp_path


def test_a_trial_run_can_point_the_results_somewhere_else(tmp_path):
    assert common.results_root({}) == common.ROOT / "results"
    assert common.results_root({"LRR_NEXT_RESULTS": ""}) == common.ROOT / "results"
    assert common.results_root({"LRR_NEXT_RESULTS": str(tmp_path)}) == tmp_path
    assert common.PUBLISHED_RETRIEVAL == common.ROOT / "results" / "raw" / "retrieval"


def test_rows_round_trip_under_the_follow_ups_own_folder(results):
    rows = [{"id": "Q1", "score": 1.0, **V1}, {"id": "Q2", "score": 0.5, **V1}]
    path = common.write_rows("link_rank", "vault-S__bonus", rows)
    assert path == results / "raw" / "next" / "link_rank" / "vault-S__bonus.jsonl"
    assert [json.loads(line) for line in path.read_text().splitlines()] == rows
    assert common.read_rows("link_rank", "vault-S__bonus") == rows
    assert common.read_rows("link_rank", "never_written") == []


def test_one_subfolder_is_allowed_and_names_are_listed_sorted(results):
    common.write_rows("judge_cal", "sheet/b__key", [{"id": "1", **V1}])
    common.write_rows("judge_cal", "sheet/a__key", [{"id": "2", **V1}])
    common.write_rows("judge_cal", "grades", [{"id": "3", **V1}])
    assert common.raw_names("judge_cal") == ["grades", "sheet/a__key", "sheet/b__key"]
    assert common.raw_names("judge_cal", "sheet/") == ["sheet/a__key", "sheet/b__key"]
    assert common.raw_names("store_ops") == []


@pytest.mark.parametrize("name", ["../retrieval/vault-S__bm25__bge-base", "a/b/c", "/abs",
                                  "", "has space", "x/../y"])
def test_a_name_that_could_leave_the_folder_is_refused(results, name):
    with pytest.raises(ValueError, match="name"):
        common.write_rows("link_rank", name, [{"id": "Q1", **V1}])
    assert not (results / "raw" / "retrieval").exists()


@pytest.mark.parametrize("slug", ["retrieval", "Bench", "a-b", "../x", ""])
def test_a_slug_must_be_a_plain_lower_case_word(results, slug):
    with pytest.raises(ValueError, match="slug"):
        common.raw_dir(slug)


def test_rows_must_name_one_code_version(results):
    with pytest.raises(ValueError, match="lack code"):
        common.write_rows("link_rank", "a", [{"id": "Q1", "commit": "abc1234"}])
    with pytest.raises(ValueError, match="does not name"):
        common.write_rows("link_rank", "a", [{"id": "Q1", "code": "unknown", "commit": "x"}])
    with pytest.raises(ValueError, match="more than one code"):
        common.write_rows("link_rank", "a", [{"id": "Q1", **V1}, {"id": "Q2", **V2}])
    with pytest.raises(ValueError, match="no rows"):
        common.write_rows("link_rank", "a", [])
    assert common.raw_names("link_rank") == []


def test_an_existing_file_is_replaced_unless_asked_not_to(results):
    common.write_rows("link_rank", "a", [{"id": "Q1", **V1}])
    common.write_rows("link_rank", "a", [{"id": "Q2", **V1}])
    assert [r["id"] for r in common.read_rows("link_rank", "a")] == ["Q2"]
    with pytest.raises(FileExistsError):
        common.write_rows("link_rank", "a", [{"id": "Q3", **V1}], replace=False)
    assert [r["id"] for r in common.read_rows("link_rank", "a")] == ["Q2"]


def test_append_row_adds_one_line_and_checks_the_version(results):
    common.append_row("global_q", "answers", {"id": "G1", **V1})
    common.append_row("global_q", "answers", {"id": "G2", **V1})
    assert [r["id"] for r in common.read_rows("global_q", "answers")] == ["G1", "G2"]
    with pytest.raises(ValueError, match="lack code"):
        common.append_row("global_q", "answers", {"id": "G3"})


def test_write_file_keeps_text_as_given(results):
    path = common.write_file("judge_cal", "sheet/demo.html", "<p>one</p>\n")
    assert path == results / "raw" / "next" / "judge_cal" / "sheet" / "demo.html"
    assert path.read_text() == "<p>one</p>\n"
    with pytest.raises(FileExistsError):
        common.write_file("judge_cal", "sheet/demo.html", "two", replace=False)


def test_run_base_carries_settings_versions_and_the_start_of_the_pass(monkeypatch):
    monkeypatch.setattr(common, "versions", lambda: dict(V1))
    monkeypatch.setattr(common, "stamp", lambda: {"at": "2026-12-09T16:00:00+00:00",
                                                  "load1": 3.5})
    assert common.run_base(chunk=[256, 32], questions_sha="df4e") == {
        "chunk": [256, 32], "questions_sha": "df4e", "code": "aaaa111111",
        "commit": "abc1234", "at": "2026-12-09T16:00:00+00:00", "load1": 3.5}


def test_a_table_gets_the_union_of_columns_and_an_empty_one_removes_the_old_file(results):
    rows = [{"method": "a", "recall@5": 0.5, **V1},
            {"method": "b", "recall@5": 0.25, "note": "sweep", **V1}]
    path = common.write_table("link_rank", "quality", rows)
    assert path == results / "summary" / "next_link_rank__quality.csv"
    assert path.read_text().splitlines() == [
        "method,recall@5,code,commit,note",
        "a,0.5,aaaa111111,abc1234,",
        "b,0.25,aaaa111111,abc1234,sweep"]
    assert common.write_table("link_rank", "quality", []) is None
    assert not path.exists()


def test_a_table_refuses_rows_of_two_code_versions(results):
    with pytest.raises(ValueError, match="more than one code"):
        common.write_table("link_rank", "quality",
                           [{"method": "a", **V1}, {"method": "b", **V2}])
    with pytest.raises(ValueError, match="more than one code"):
        common.write_table("link_rank", "quality",
                           [{"method": "a", "code": "aaaa111111|bbbb222222",
                             "commit": "abc1234|def5678"}])
    assert not (results / "summary").exists()


def test_remove_tables_takes_only_this_follow_ups_tables(results):
    common.write_table("link_rank", "quality", [{"m": 1, **V1}])
    common.write_table("link_rank", "latency", [{"m": 1, **V1}])
    common.write_table("link_rank_two", "quality", [{"m": 1, **V1}])
    (results / "summary" / "retrieval.csv").write_text("kept\n")
    removed = common.remove_tables("link_rank")
    assert sorted(p.name for p in removed) == ["next_link_rank__latency.csv",
                                               "next_link_rank__quality.csv"]
    assert sorted(p.name for p in (results / "summary").iterdir()) == [
        "next_link_rank_two__quality.csv", "retrieval.csv"]


def test_remove_tables_leaves_the_tables_named_in_keep(results):
    common.write_table("link_rank", "quality", [{"m": 1, **V1}])
    common.write_table("link_rank", "latency", [{"m": 1, **V1}])
    common.write_table("link_rank", "vectors", [{"m": 1, **V1}])
    removed = common.remove_tables("link_rank", keep=("vectors", "absent"))
    assert sorted(p.name for p in removed) == ["next_link_rank__latency.csv",
                                               "next_link_rank__quality.csv"]
    assert [p.name for p in (results / "summary").iterdir()] == [
        "next_link_rank__vectors.csv"]


def test_same_code_returns_the_one_version_behind_several_parts():
    assert common.same_code([{"id": 1, **V1}], [{"id": 2, **V1}]) == V1
    with pytest.raises(ValueError, match="more than one code"):
        common.same_code([{"id": 1, **V1}], [{"id": 2, **V2}])
    with pytest.raises(ValueError, match="lack code"):
        common.same_code([{"id": 1}])


def test_published_rows_are_read_sorted_by_question(results):
    folder = results / "raw" / "retrieval"
    folder.mkdir(parents=True)
    (folder / "vault-S__bm25__bge-base.jsonl").write_text(
        json.dumps({"id": "F002", "mrr": 0.5}) + "\n" + json.dumps({"id": "F001", "mrr": 1.0})
        + "\n")
    assert common.published("vault-S", "bm25") == [{"id": "F001", "mrr": 1.0},
                                                   {"id": "F002", "mrr": 0.5}]
    with pytest.raises(FileNotFoundError, match="vault-S__dense__bge-base.jsonl"):
        common.published("vault-S", "dense")


def test_reproduce_row_counts_what_differs_and_by_how_much():
    old = [{"id": "A", "mrr": 1.0, "docs": ["x", "y"], "code": "old0000000", "commit": "c0"},
           {"id": "B", "mrr": 0.5, "docs": ["x"], "code": "old0000000", "commit": "c0"},
           {"id": "C", "mrr": 0.0, "docs": [], "code": "old0000000", "commit": "c0"}]
    new = [{"id": "A", "mrr": 1.0, "docs": ["x", "y"], **V1},
           {"id": "B", "mrr": 0.25, "docs": ["x"], **V1},
           {"id": "D", "mrr": 1.0, "docs": ["z"], **V1}]
    assert common.reproduce_row(old, new, ("mrr", "docs")) == {
        "compared": 2, "equal": 1, "differing": "B", "max_abs_diff": 0.25,
        "only_published": 1, "only_rerun": 1, "reproduces": False,
        "published_code": "old0000000", "published_commit": "c0"}
    same = common.reproduce_row(old, [dict(r, **V1) for r in old], ("mrr", "docs"))
    assert (same["compared"], same["equal"], same["differing"], same["max_abs_diff"],
            same["reproduces"]) == (3, 3, "", 0.0, True)


def test_reproduce_row_can_allow_a_float_tolerance():
    old = [{"id": "A", "score": 0.5, **V1}]
    new = [{"id": "A", "score": 0.5 + 1e-9, **V1}]
    assert common.reproduce_row(old, new, ("score",))["reproduces"] is False
    close = common.reproduce_row(old, new, ("score",), tolerance=1e-6)
    assert close["reproduces"] is True and close["equal"] == 1


def test_paired_row_reports_the_difference_and_who_is_ahead():
    a, b = [1.0, 1.0, 0.0, 1.0, 0.5], [0.0, 1.0, 0.0, 0.0, 1.0]
    row = common.paired_row(a, b)
    assert (row["n"], row["mean_a"], row["mean_b"], row["diff"]) == (5, 0.7, 0.4, 0.3)
    assert (row["differing"], row["ahead"], row["behind"]) == (3, 2, 1)
    assert (row["low"], row["high"], row["p"]) == tuple(
        stats.paired_diff(a, b)[k] for k in ("low", "high", "p"))
    with pytest.raises(ValueError, match="same questions"):
        common.paired_row([1.0], [1.0, 0.0])


def test_holm_adjusts_in_the_order_given():
    assert common.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert common.holm([0.5, 0.9]) == [1.0, 1.0]
    assert common.holm([]) == []


def test_the_exact_sign_test_counts_both_tails():
    assert common.sign_p(6, 0) == 0.03125
    assert common.sign_p(0, 5) == 0.0625
    assert common.sign_p(7, 1) == 0.0703125
    assert common.sign_p(3, 3) == 1.0
    assert common.sign_p(0, 0) == 1.0
    with pytest.raises(ValueError, match="counts"):
        common.sign_p(-1, 2)


def test_rows_from_uncommitted_code_are_refused_among_the_repository_s_results(
        results, monkeypatch):
    dirty = {"code": "aaaa111111+dirty.1234abcd", "commit": "abc1234+dirty"}
    # a trial folder takes them: that is what it is for
    common.write_rows("link_rank", "trial", [{"id": "Q1", **dirty}])
    common.write_table("link_rank", "trial", [{"m": 1, **dirty}])
    # the repository's own results folder does not
    monkeypatch.setattr(common, "REPO_RESULTS", results)
    with pytest.raises(ValueError, match="uncommitted"):
        common.write_rows("link_rank", "final", [{"id": "Q1", **dirty}])
    with pytest.raises(ValueError, match="uncommitted"):
        common.append_row("link_rank", "final", {"id": "Q1", **dirty})
    with pytest.raises(ValueError, match="uncommitted"):
        common.write_table("link_rank", "final", [{"m": 1, **dirty}])
    assert common.raw_names("link_rank") == ["trial"]
    assert common.write_rows("link_rank", "final", [{"id": "Q1", **V1}]).exists()

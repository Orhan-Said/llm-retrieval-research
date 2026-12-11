"""The summary refuses to combine results of different code, names the code and
commits behind every table, and leaves no stale table behind."""

import csv

import pytest

from lrr import summary
from lrr.store import append_row

KINDS = ["factoid", "factoid", "multi-hop", "multi-hop"]


def rows(recalls, code="c0de", commit="abc1234", **extra):
    return [{"id": f"Q{i}", "corpus": "toy", "type": kind, "subtype": "plain",
             "seconds": 0.001, "context_tokens": 100, "recall@5": value,
             "complete@5": float(value == 1.0), "recall@10": value, "mrr": value,
             "ndcg@10": value, "shown_recall@5": value, "shown_complete@5": 0.0,
             "chunk": [256, 32], "child": [64, 16], "questions_sha": "abc",
             "code": code, "commit": commit, **extra}
            for i, (value, kind) in enumerate(zip(recalls, KINDS, strict=True))]


DENSE = [1.0, 0.0, 0.5, 0.5]
HYBRID = [1.0, 1.0, 1.0, 1.0]


def write_run(raw, method, run, corpus="toy", embedder="fake"):
    for row in run:
        append_row(raw / "retrieval" / f"{corpus}__{method}__{embedder}.jsonl", row)


def write_latency(raw, code="c0de", commit="abc1234", corpus="toy", embedder="fake", **extra):
    path = raw / "retrieval_latency" / f"{corpus}__{embedder}.jsonl"
    for round_ in (1, 2):
        for method in ("dense", "hybrid"):
            append_row(path, {"corpus": corpus, "embedder": embedder, "method": method,
                              "round": round_, "latencies_ms": [1.0, 2.0], "errors": 0,
                              "load1": 1.0, "chunk": [256, 32], "questions_sha": "abc",
                              "code": code, "commit": commit, **extra})
    return path


def write_index(raw, codes=("c0de",), commit="abc1234"):
    path = raw / "index" / "toy__fake.jsonl"
    for repeat, code in enumerate(codes):
        for step, seconds in (("read", 1.0), ("embed", 10.0)):
            append_row(path, {"corpus": "toy", "embedder": "fake", "step": step,
                              "repeat": repeat, "seconds": seconds, "items": 4, "bytes": 100,
                              "load1": 1.0, "code": code, "commit": commit})
    return path


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    return tmp_path / "raw"


def header(path):
    with path.open(newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


# R1: files of one corpus and embedder must come from one code version


def test_files_written_by_different_code_are_refused_naming_files_and_codes(raw):
    write_run(raw, "dense", rows(DENSE, code="aaaa"))
    write_run(raw, "hybrid", rows(HYBRID, code="bbbb+dirty.1234abcd"))
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == (
        "toy fake: the files were written by different code and cannot be compared: "
        "toy__dense__fake.jsonl (code aaaa), toy__hybrid__fake.jsonl (code "
        "bbbb+dirty.1234abcd); rerun lrr.run_retrieval for toy fake")


def test_the_provenance_check_itself_refuses_files_of_different_code():
    # check_code refuses this first in load_retrieval; this is the check behind it
    runs = {("toy", "fake", "dense"): rows(DENSE, code="aaaa"),
            ("toy", "fake", "hybrid"): rows(HYBRID, code="bbbb")}
    with pytest.raises(ValueError) as error:
        summary.check_provenance(runs)
    assert str(error.value) == "toy fake: the files disagree on code: dense, hybrid"


@pytest.mark.parametrize("others", [[], ["hybrid"]])
def test_a_file_without_chunking_or_questions_is_refused(raw, others):
    # Alone or beside complete files: a score whose chunking and question file are not
    # recorded cannot be shown to belong beside any other.
    unrecorded = ("chunk", "child", "questions_sha")
    write_run(raw, "dense", [{k: v for k, v in r.items() if k not in unrecorded}
                             for r in rows(DENSE)])
    for method in others:
        write_run(raw, method, rows(HYBRID))
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == (
        "toy__dense__fake.jsonl: rows lack chunk, child, questions_sha, so the chunking or "
        "the question file they were scored on is not recorded; rerun lrr.run_retrieval "
        "for toy fake")


def test_files_that_record_another_chunking_are_refused_naming_the_field(raw):
    write_run(raw, "dense", rows(DENSE, chunk=[128, 16]))
    write_run(raw, "hybrid", rows(HYBRID))
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == "toy fake: the files disagree on chunk: dense, hybrid"


@pytest.mark.parametrize(("field", "value", "shown"), [
    ("code", "unknown", "'unknown'"), ("code", None, "None"), ("code", "", "''"),
    ("code", 0, "0"), ("commit", "unknown", "'unknown'")])
def test_a_version_git_could_not_name_is_refused_not_taken_as_equal(raw, field, value, shown):
    # Two files that both say 'unknown' must not pass as the same code
    write_run(raw, "dense", rows(DENSE, **{field: value}))
    write_run(raw, "hybrid", rows(HYBRID, **{field: value}))
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == (f"toy__dense__fake.jsonl: rows carry {field} {shown}, which "
                                "does not name a code version; rerun lrr.run_retrieval for "
                                "toy fake")


@pytest.mark.parametrize("dropped", ["code", "commit"])
def test_rows_without_the_code_version_are_refused_with_a_rerun_message(raw, dropped):
    run = [{k: v for k, v in r.items() if k != dropped} for r in rows(DENSE)]
    write_run(raw, "dense", run)
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == (f"toy__dense__fake.jsonl: rows lack {dropped}, the code "
                                "version that wrote them; rerun lrr.run_retrieval for toy fake")


def test_two_commits_of_one_code_load_and_both_commits_are_named(raw):
    write_run(raw, "dense", rows(DENSE, commit="aaaaaaa"))
    write_run(raw, "hybrid", rows(HYBRID, commit="bbbbbbb"))
    runs = summary.load_retrieval()
    table = {r["method"]: r for r in summary.retrieval_table(runs) if r["questions"] == "all"}
    assert [(table[m]["code"], table[m]["commit"]) for m in ("dense", "hybrid")] == [
        ("c0de", "aaaaaaa"), ("c0de", "bbbbbbb")]
    against = next(p for p in summary.retrieval_pairs(runs) if p["questions"] == "all")
    assert (against["code"], against["commit"]) == ("c0de", "aaaaaaa|bbbbbbb")
    pair = next(p for p in summary.method_pairs(runs) if p["questions"] == "all")
    assert (pair["code"], pair["commit"]) == ("c0de", "aaaaaaa|bbbbbbb")


# R2: a file of a method the registry no longer has


def test_a_file_of_a_method_lrr_run_retrieval_does_not_have_is_refused(raw):
    write_run(raw, "dense", rows(DENSE))
    write_run(raw, "old_renamed", rows(HYBRID))
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == (
        "toy__old_renamed__fake.jsonl: lrr.run_retrieval has no method old_renamed for toy "
        "fake, so the file is left over from a renamed or removed method; delete it")


def test_graph_methods_are_known_only_on_a_vault(raw):
    write_run(raw, "graph_expand", rows(DENSE))
    with pytest.raises(ValueError, match="has no method graph_expand for toy fake"):
        summary.load_retrieval()


# R3: the latency file must come from the code of the quality files


def test_a_latency_file_with_two_code_values_is_refused(raw):
    path = write_latency(raw, code="aaaa")
    write_latency(raw, code="bbbb")
    with pytest.raises(ValueError) as error:
        summary.latency_table({})
    assert str(error.value) == (
        f"{path.name} (retrieval latency): rows come from more than one code version "
        "(aaaa, bbbb); rerun lrr.retrieval.latency for toy fake")


def test_latency_of_other_code_than_the_quality_files_is_refused(raw):
    write_run(raw, "dense", rows(DENSE, code="aaaa"))
    write_latency(raw, code="bbbb")
    runs = summary.load_retrieval()
    with pytest.raises(ValueError) as error:
        summary.latency_table(runs)
    assert str(error.value) == (
        "toy__fake.jsonl (retrieval latency): code bbbb differs from code aaaa of the "
        "retrieval files of toy fake; rerun one of them so both come from the same code")


@pytest.mark.parametrize(("field", "value", "shown"), [
    ("chunk", [512, 64], "[512, 64] differs from [256, 32]"),
    ("questions_sha", "def", "def differs from abc")])
def test_latency_of_other_chunking_or_questions_is_refused(raw, field, value, shown):
    write_run(raw, "dense", rows(DENSE))
    write_latency(raw, **{field: value})
    with pytest.raises(ValueError) as error:
        summary.latency_table(summary.load_retrieval())
    assert str(error.value) == (f"toy__fake.jsonl (retrieval latency): {field} {shown} in "
                                "the retrieval files of toy fake; rerun one of them")


def test_latency_rows_without_code_are_refused(raw):
    path = raw / "retrieval_latency" / "toy__fake.jsonl"
    append_row(path, {"corpus": "toy", "embedder": "fake", "method": "dense", "round": 1,
                      "latencies_ms": [1.0], "errors": 0, "load1": 1.0})
    with pytest.raises(ValueError) as error:
        summary.latency_table({})
    assert str(error.value) == ("toy__fake.jsonl (retrieval latency): rows lack code, commit; "
                                "rerun lrr.retrieval.latency for toy fake")


def test_a_latency_file_of_unknown_code_is_refused(raw):
    write_latency(raw, code="unknown")
    with pytest.raises(ValueError) as error:
        summary.latency_table({})
    assert str(error.value) == ("toy__fake.jsonl (retrieval latency): rows carry code "
                                "'unknown', which does not name a code version; rerun "
                                "lrr.retrieval.latency for toy fake")


def test_a_latency_file_that_does_not_record_its_chunking_is_refused(raw):
    path = raw / "retrieval_latency" / "toy__fake.jsonl"
    append_row(path, {"corpus": "toy", "embedder": "fake", "method": "dense", "round": 1,
                      "latencies_ms": [1.0], "errors": 0, "load1": 1.0, "code": "c0de",
                      "commit": "abc1234"})
    with pytest.raises(ValueError) as error:
        summary.latency_table({})
    assert str(error.value) == (
        "toy__fake.jsonl (retrieval latency): rows lack chunk, questions_sha, so the "
        "chunking or the question file they were timed on is not recorded; rerun "
        "lrr.retrieval.latency for toy fake")


def test_latency_of_the_same_code_carries_code_and_commit(raw):
    write_run(raw, "dense", rows(DENSE))
    write_latency(raw, commit="fffffff")
    table = summary.latency_table(summary.load_retrieval())
    assert [(r["method"], r["rounds"], r["code"], r["commit"]) for r in table] == [
        ("dense", 2, "c0de", "fffffff"), ("hybrid", 2, "c0de", "fffffff")]


# R5: the index table


def test_an_index_file_of_two_code_versions_is_refused(raw):
    write_index(raw, codes=("aaaa", "bbbb"))
    with pytest.raises(ValueError) as error:
        summary.index_table({"dense": ("read", "embed")})
    assert str(error.value) == (
        "toy__fake.jsonl (index build): rows come from more than one code version "
        "(aaaa, bbbb); rerun lrr.index_stats --corpus toy --embedder fake")


def test_index_rows_without_code_are_refused(raw):
    append_row(raw / "index" / "toy__fake.jsonl", {"step": "read", "repeat": 0, "seconds": 1.0,
                                                   "items": 4, "bytes": 100, "load1": 1.0})
    with pytest.raises(ValueError, match=r"^toy__fake.jsonl \(index build\): rows lack code, "
                                         r"commit; rerun lrr.index_stats --corpus toy "):
        summary.index_table({})


def test_an_index_file_of_unknown_code_is_refused(raw):
    write_index(raw, codes=("unknown",))
    with pytest.raises(ValueError) as error:
        summary.index_table({})
    assert str(error.value) == ("toy__fake.jsonl (index build): rows carry code 'unknown', "
                                "which does not name a code version; rerun lrr.index_stats "
                                "--corpus toy --embedder fake")


def test_an_index_file_from_other_code_than_the_quality_files_is_refused(raw):
    write_run(raw, "dense", rows(DENSE))
    write_index(raw, codes=("0ther",))
    with pytest.raises(ValueError) as error:
        summary.index_table({"dense": ("read", "embed")}, summary.load_retrieval())
    assert str(error.value) == (
        "toy__fake.jsonl (index build): code 0ther differs from code c0de of the retrieval "
        "files of toy fake; rerun one of them so both come from the same code")


def test_an_index_file_of_the_quality_files_code_is_summarised(raw):
    write_run(raw, "dense", rows(DENSE))
    write_index(raw)
    table = summary.index_table({"dense": ("read", "embed")}, summary.load_retrieval())
    assert [(r["kind"], r["name"], r["seconds"]) for r in table] == [
        ("step", "read", 1.0), ("step", "embed", 10.0), ("method", "dense", 11.0)]


def test_every_index_row_names_its_code_and_commit(raw):
    write_index(raw)
    table = summary.index_table({"dense": ("read", "embed")})
    assert [(r["kind"], r["name"], r["code"], r["commit"]) for r in table] == [
        ("step", "read", "c0de", "abc1234"), ("step", "embed", "c0de", "abc1234"),
        ("method", "dense", "c0de", "abc1234")]


# R8: the comparison with dense says on how many questions the methods differ


def test_the_comparison_with_dense_counts_the_questions_that_differ():
    runs = {("toy", "fake", "dense"): rows(DENSE), ("toy", "fake", "hybrid"): rows(HYBRID)}
    against = {(p["questions"], p["metric"]): p for p in summary.retrieval_pairs(runs)}
    assert against["all", "recall@5"]["differing"] == 3
    assert against["factoid", "recall@5"]["differing"] == 1
    assert list(against["all", "recall@5"]) == [
        "corpus", "embedder", "method", "against", "questions", "n", "metric", "diff", "low",
        "high", "p", "differing", "code", "commit"]


# R4 and R7: what write_all writes, says and removes


def test_every_table_written_ends_with_code_and_commit(raw, capsys):
    write_run(raw, "dense", rows(DENSE))
    write_run(raw, "hybrid", rows(HYBRID))
    write_latency(raw)
    write_index(raw)
    summary.write_all()
    out = summary.OUT
    names = sorted(p.name for p in out.iterdir())
    assert names == ["index_build.csv", "retrieval.csv", "retrieval_latency.csv",
                     "retrieval_pairs.csv", "retrieval_vs_dense.csv"]
    assert {name: header(out / name)[-2:] for name in names} == {
        name: ["code", "commit"] for name in names}
    assert "uncommitted" not in capsys.readouterr().out


def test_tables_from_a_dirty_tree_are_named_in_one_line(raw, capsys):
    dirty = "c0de+dirty.1234abcd"
    write_run(raw, "dense", rows(DENSE, code=dirty, commit="abc1234+dirty"))
    write_run(raw, "hybrid", rows(HYBRID, code=dirty, commit="abc1234+dirty"))
    write_index(raw, codes=(dirty,))
    write_latency(raw, corpus="other")  # from a clean tree, so it is not named
    summary.write_all()
    lines = [line for line in capsys.readouterr().out.splitlines() if "uncommitted" in line]
    assert lines == ["note: retrieval.csv, retrieval_vs_dense.csv, retrieval_pairs.csv, "
                     "index_build.csv come from a tree with uncommitted changes (their code "
                     "ends in +dirty); rerun from a clean commit before reporting them"]


def test_without_retrieval_rows_the_timings_are_still_written_and_stale_tables_removed(
        raw, capsys):
    out = summary.OUT
    out.mkdir(parents=True)
    for name in ("retrieval.csv", "retrieval_vs_dense.csv", "retrieval_pairs.csv"):
        (out / name).write_text("corpus\nold\n")
    write_latency(raw)
    write_index(raw)
    summary.write_all()
    printed = capsys.readouterr().out.splitlines()
    assert sorted(p.name for p in out.iterdir()) == ["index_build.csv", "retrieval_latency.csv"]
    assert printed[-1] == ("no rows for retrieval.csv, retrieval_vs_dense.csv, "
                           "retrieval_pairs.csv, retrieval_conditions.csv, "
                           "retrieval_contrasts.csv; removed the old "
                           "retrieval.csv, retrieval_vs_dense.csv, retrieval_pairs.csv")


def test_an_empty_table_without_an_old_csv_is_named_but_nothing_is_removed(raw, capsys):
    write_run(raw, "dense", rows(DENSE))
    write_run(raw, "hybrid", rows(HYBRID))
    summary.write_all()
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == ("no rows for retrieval_conditions.csv, retrieval_contrasts.csv, "
                           "retrieval_latency.csv, index_build.csv")
    assert not (summary.OUT / "retrieval_latency.csv").exists()


def test_one_file_holding_rows_of_two_code_versions_is_refused(raw):
    write_run(raw, "dense", [*rows(DENSE, code="aaaa")[:2], *rows(DENSE, code="bbbb")[2:]])
    with pytest.raises(ValueError, match=r"toy__dense__fake.jsonl \(code aaaa\|bbbb\)"):
        summary.load_retrieval()

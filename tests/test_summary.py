import pytest

from lrr import summary
from lrr.store import append_row


def rows(recalls, kinds, corpus="toy", subtypes=None):
    subtypes = subtypes or ["plain"] * len(kinds)
    return [{"id": f"Q{i}", "corpus": corpus, "type": kind, "subtype": subtypes[i],
             "seconds": 0.001 * (i + 1), "context_tokens": 100,
             "recall@5": value, "complete@5": float(value == 1.0), "recall@10": value,
             "mrr": value, "ndcg@10": value, "shown_recall@5": value / 2,
             "shown_complete@5": 0.0}
            for i, (value, kind) in enumerate(zip(recalls, kinds, strict=True))]


KINDS = ["factoid", "factoid", "multi-hop", "multi-hop"]
RUNS = {("toy", "fake", "dense"): rows([1.0, 0.0, 0.5, 0.5], KINDS),
        ("toy", "fake", "hybrid"): rows([1.0, 1.0, 1.0, 1.0], KINDS)}


def test_the_table_has_a_row_for_all_questions_and_one_per_type():
    table = summary.retrieval_table(RUNS)
    dense = {r["questions"]: r for r in table if r["method"] == "dense"}
    assert sorted(dense) == ["all", "factoid", "multi-hop"]
    assert (dense["all"]["n"], dense["all"]["recall@5"]) == (4, 0.5)
    assert (dense["factoid"]["recall@5"], dense["multi-hop"]["recall@5"]) == (0.5, 0.5)
    assert dense["multi-hop"]["complete@5"] == 0.0
    assert dense["all"]["recall@5_low"] < 0.5 < dense["all"]["recall@5_high"]
    # Was (0.5, 0.5): a bootstrap of [0.5, 0.5] cannot move. Wilson on 1 of 2 instead,
    # (0.0945, 0.9055) at four decimals before R9 and six since
    assert (dense["multi-hop"]["recall@5_low"], dense["multi-hop"]["recall@5_high"]) == (
        0.094531, 0.905469)
    assert dense["all"]["shown_recall@5"] == 0.25
    # Quality-pass seconds come from one sequential pass per method; they are kept in
    # the raw rows but must not reach a table that compares methods.
    assert "p50_ms" not in dense["all"] and "p95_ms" not in dense["all"]
    assert dense["all"]["context_tokens"] == 100


def test_the_public_set_is_broken_down_by_hop_count_because_it_has_one_type():
    hops = ["2hop", "2hop", "3hop", "4hop"]
    runs = {("musique", "fake", "dense"): rows([1.0, 0.0, 0.5, 0.25], ["multi-hop"] * 4,
                                               "musique", hops),
            ("musique", "fake", "bm25"): rows([1.0, 1.0, 0.5, 0.0], ["multi-hop"] * 4,
                                              "musique", hops)}
    table = {r["questions"]: r for r in summary.retrieval_table(runs) if r["method"] == "dense"}
    assert sorted(table) == ["2hop", "3hop", "4hop", "all"]
    assert (table["2hop"]["n"], table["2hop"]["recall@5"], table["4hop"]["recall@5"]) == (
        2, 0.5, 0.25)
    pairs = {p["questions"]: p for p in summary.retrieval_pairs(runs) if p["metric"] == "recall@5"}
    assert (pairs["2hop"]["diff"], pairs["4hop"]["diff"], pairs["all"]["n"]) == (0.5, -0.25, 4)


def test_methods_are_compared_with_the_baseline_question_by_question():
    pairs = summary.retrieval_pairs(RUNS)
    assert {p["method"] for p in pairs} == {"hybrid"}
    overall = next(p for p in pairs if p["questions"] == "all" and p["metric"] == "recall@5")
    assert (overall["n"], overall["diff"], overall["against"]) == (4, 0.5, "dense")
    hops = next(p for p in pairs if p["questions"] == "multi-hop" and p["metric"] == "recall@5")
    # p was 0.0 before #52; one more draw per tail makes the floor 2 / 10,001
    assert (hops["diff"], hops["low"], hops["high"], hops["p"]) == (0.5, 0.5, 0.5, 0.0002)
    # "differing" since R8; "code" and "commit" since R4 (empty: these rows carry none)
    assert list(overall) == ["corpus", "embedder", "method", "against", "questions", "n",
                             "metric", "diff", "low", "high", "p", "differing", "code",
                             "commit"]


def test_a_method_run_on_other_questions_cannot_be_paired():
    other = {**RUNS, ("toy", "fake", "bm25"): rows([1.0], ["factoid"])}
    with pytest.raises(ValueError, match="not the same questions"):
        summary.retrieval_pairs(other)


def test_files_are_read_by_name_and_written_as_csv(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    summary.main()
    # Was "no retrieval rows yet" and an early return; now every empty table is named
    assert capsys.readouterr().out.strip() == (
        "no rows for retrieval.csv, retrieval_vs_dense.csv, retrieval_pairs.csv, "
        "retrieval_conditions.csv, retrieval_contrasts.csv, retrieval_latency.csv, "
        "index_build.csv")
    for (corpus, embedder, method), run in RUNS.items():
        for row in reversed(stamped(run)):  # written out of order, read back sorted
            append_row(tmp_path / "raw" / "retrieval" / f"{corpus}__{method}__{embedder}.jsonl", row)
    loaded = summary.load_retrieval()
    assert [r["id"] for r in loaded["toy", "fake", "dense"]] == ["Q0", "Q1", "Q2", "Q3"]
    summary.main()
    text = (tmp_path / "summary" / "retrieval.csv").read_text().splitlines()
    assert text[0].startswith("corpus,embedder,method,questions,n,recall@5,recall@5_low")
    assert len(text) == 1 + 6
    assert (tmp_path / "summary" / "retrieval_vs_dense.csv").exists()


def test_index_steps_are_medians_and_methods_add_up_the_steps_they_need(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path)
    path = tmp_path / "index" / "toy__fake.jsonl"
    for repeat, (read, embed) in enumerate([(1.0, 10.0), (3.0, 30.0), (2.0, 20.0)]):
        append_row(path, {"step": "read", "repeat": repeat, "seconds": read, "items": 4,
                          "bytes": 100, "load1": 2.0 + repeat, **MADE})
        append_row(path, {"step": "embed", "repeat": repeat, "seconds": embed, "items": 9,
                          "bytes": 900, "load1": 1.0, **MADE})
    table = summary.index_table({"dense": ("read", "embed"), "sql": ("read", "tables")})
    steps = {r["name"]: r for r in table if r["kind"] == "step"}
    assert (steps["read"]["seconds"], steps["read"]["seconds_min"], steps["read"]["seconds_max"]) == (
        2.0, 1.0, 3.0)
    assert (steps["embed"]["items"], steps["embed"]["bytes"], steps["read"]["load1_max"]) == (
        9, 900, 4.0)
    methods = {r["name"]: r["seconds"] for r in table if r["kind"] == "method"}
    assert methods == {"dense": 22.0}  # "sql" needs a step that was not measured, so no row


MADE = {"code": "c0de", "commit": "abc1234"}  # rows carry both since R1


def write_run(root, corpus, method, embedder, run):
    for row in run:
        append_row(root / "retrieval" / f"{corpus}__{method}__{embedder}.jsonl", row)


def stamped(run, **fields):
    return [{**r, "chunk": [256, 32], "child": [64, 16], "questions_sha": "abc", **MADE,
             **fields} for r in run]


def test_a_question_counted_twice_in_one_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path)
    run = RUNS["toy", "fake", "dense"]
    write_run(tmp_path, "toy", "dense", "fake", [*run, run[2]])
    with pytest.raises(ValueError, match="toy dense fake: question ids repeat: Q2"):
        summary.load_retrieval()


@pytest.mark.parametrize("change", [{"chunk": [512, 64]}, {"questions_sha": "def"},
                                    {"child": [128, 16]}])
def test_files_of_one_corpus_and_embedder_must_share_chunking_and_questions(
        tmp_path, monkeypatch, change):
    monkeypatch.setattr(summary, "RAW", tmp_path)
    write_run(tmp_path, "toy", "dense", "fake", stamped(RUNS["toy", "fake", "dense"]))
    write_run(tmp_path, "toy", "hybrid", "fake", stamped(RUNS["toy", "fake", "hybrid"], **change))
    # Was "disagree on chunking or question file": since code is checked too (R1), the
    # message names the field that differs
    with pytest.raises(ValueError) as error:
        summary.load_retrieval()
    assert str(error.value) == f"toy fake: the files disagree on {next(iter(change))}: dense, hybrid"


def test_matching_provenance_and_other_embedders_load(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path)
    write_run(tmp_path, "toy", "dense", "fake", stamped(RUNS["toy", "fake", "dense"]))
    write_run(tmp_path, "toy", "hybrid", "fake", stamped(RUNS["toy", "fake", "hybrid"]))
    write_run(tmp_path, "toy", "dense", "small", stamped(RUNS["toy", "fake", "dense"],
                                                         chunk=[512, 64]))
    assert sorted(summary.load_retrieval()) == [("toy", "fake", "dense"),
                                                ("toy", "fake", "hybrid"),
                                                ("toy", "small", "dense")]


def test_latency_comes_from_the_interleaved_rounds(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    path = tmp_path / "raw" / "retrieval_latency" / "toy__fake.jsonl"
    for round_, (dense, bm25) in enumerate([([10.0, 30.0], [1.0, 2.0]),
                                            ([20.0, 40.0], [1.0, 3.0])], start=1):
        for method, values in (("dense", dense), ("bm25", bm25)):
            append_row(path, {"corpus": "toy", "embedder": "fake", "method": method,
                              "round": round_, "latencies_ms": values, "errors": 0,
                              "load1": 2.0 * round_, "chunk": [256, 32],
                              "questions_sha": "abc", **MADE})
    table = {r["method"]: r for r in summary.latency_table({})}
    assert (table["dense"]["p50_ms"], table["dense"]["p50_ms_min"],
            table["dense"]["p50_ms_max"]) == (25.0, 20.0, 30.0)
    assert (table["bm25"]["rounds"], table["bm25"]["load1_max"]) == (2, 4.0)
    for (corpus, embedder, method), run in RUNS.items():
        write_run(tmp_path / "raw", corpus, method, embedder, stamped(run))
    summary.main()
    text = (tmp_path / "summary" / "retrieval_latency.csv").read_text().splitlines()
    assert text[0] == ("corpus,embedder,method,rounds,queries_per_round,p50_ms,p50_ms_min,"
                       "p50_ms_max,p95_ms,errors,load1_min,load1_max,code,commit")
    assert len(text) == 3


def test_each_cell_says_whether_its_interval_is_wilson_or_bootstrap():
    dense = {r["questions"]: r for r in summary.retrieval_table(RUNS) if r["method"] == "dense"}
    # multi-hop complete@5 is 0 of 2: a bootstrap would say (0, 0). Wilson's high end
    # for 0 of n is z^2 / (n + z^2), 0.65762 for n = 2 (0.6576 at four decimals)
    hops = dense["multi-hop"]
    assert (hops["complete@5"], hops["complete@5_low"], hops["complete@5_high"],
            hops["complete@5_interval"]) == (0.0, 0.0, 0.65762, "wilson")
    # Was ("bootstrap", "bootstrap"): the method followed the values that occurred.
    # Every retrieval metric is bounded in [0, 1], so every cell gets Wilson on its sum.
    # 2 of 4 was (0.15, 0.85) at four decimals.
    assert (dense["all"]["recall@5_low"], dense["all"]["recall@5_high"],
            dense["all"]["recall@5_interval"], hops["recall@5_interval"]) == (
        0.150039, 0.849961, "wilson", "wilson")
    assert dense["factoid"]["recall@5_interval"] == "wilson"  # values 1 and 0


def test_cells_keep_six_decimals_so_the_report_rounds_once():
    # 4 of 63 is 0.063492, which the report prints as 0.063. Rounded to four decimals
    # first it is 0.0635, which prints as 0.064: rounded twice, it moves.
    values = [1.0] * 4 + [0.0] * 59
    cell = summary.cells("recall@5", values)
    assert summary.DECIMALS == 6
    assert cell["recall@5"] == 0.063492
    assert f"{cell['recall@5']:.3f}" == "0.063"
    assert f"{round(4 / 63, 4):.3f}" == "0.064"


def test_a_retrieval_metric_outside_the_unit_range_is_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        summary.cells("recall@5", [0.5, 1.5])


LINK_KINDS = ["link-following"] * 4 + ["multi-hop"]
LINK_SUBTYPES = ["backlink/callers", "backlink/mentees", "opaque/duration",
                 "alias/decision.chosen", "facilitator/joined"]


def link_runs(**recalls):
    return {("vault-S", "fake", method): rows(values, LINK_KINDS, "vault-S", LINK_SUBTYPES)
            for method, values in recalls.items()}


def test_link_following_is_also_broken_down_by_family():
    runs = link_runs(dense=[1.0, 0.0, 0.5, 1.0, 0.0], bm25=[1.0, 1.0, 0.0, 1.0, 0.0])
    dense = {r["questions"]: r for r in summary.retrieval_table(runs) if r["method"] == "dense"}
    # multi-hop subtypes are relation paths, not families, so they get no rows
    assert sorted(dense) == ["all", "link-following", "link-following/alias",
                             "link-following/backlink", "link-following/opaque", "multi-hop"]
    assert (dense["link-following/backlink"]["n"],
            dense["link-following/backlink"]["recall@5"]) == (2, 0.5)
    pairs = {p["questions"] for p in summary.method_pairs(runs)}
    assert pairs == {"all", "link-following", "multi-hop", "link-following/alias",
                     "link-following/backlink", "link-following/opaque"}
    # the file against dense keeps its rows: all questions and each type
    assert {p["questions"] for p in summary.retrieval_pairs(runs)} == {
        "all", "link-following", "multi-hop"}


def test_the_pairs_file_compares_each_step_with_its_control():
    runs = {("toy", "fake", method): rows(values, KINDS) for method, values in {
        "bm25": [1.0, 1.0, 0.0, 0.5], "dense": [1.0, 0.0, 0.5, 0.5],
        "graph_expand": [1.0, 1.0, 1.0, 1.0], "hybrid": [1.0, 1.0, 0.5, 0.5],
        "hybrid_rerank": [1.0, 0.0, 0.5, 1.0]}.items()}
    pairs = summary.method_pairs(runs)
    # hybrid_rerank_p80 and the other graph methods have no file here, so their pairs
    # are skipped rather than refused
    assert {(p["method"], p["baseline"]) for p in pairs} == {
        ("bm25", "dense"), ("graph_expand", "dense"), ("hybrid", "dense"),
        ("hybrid_rerank", "dense"), ("hybrid", "bm25"), ("hybrid_rerank", "hybrid"),
        ("hybrid_rerank", "bm25"), ("graph_expand", "hybrid_rerank"),
        ("graph_expand", "bm25"), ("graph_expand", "hybrid")}
    assert {p["metric"] for p in pairs} == {"recall@5", "complete@5", "recall@10", "mrr",
                                            "ndcg@10", "shown_recall@5"}
    links = next(p for p in pairs if (p["method"], p["baseline"], p["questions"], p["metric"])
                 == ("graph_expand", "hybrid_rerank", "all", "recall@5"))
    # p was 0.1176 at four decimals: 2 * 588 / 10,001, where 587 of the draws pick only
    # the two questions that tie, and the observed sample counts as one more
    assert links == {"corpus": "toy", "embedder": "fake", "method": "graph_expand",
                     "baseline": "hybrid_rerank", "questions": "all", "n": 4,
                     "metric": "recall@5", "diff": 0.375, "low": 0.0, "high": 0.75,
                     "p": 0.117588, "differing": 2, "ahead": 2, "behind": 0, "code": "",
                     "commit": ""}
    assert list(links) == ["corpus", "embedder", "method", "baseline", "questions", "n",
                           "metric", "diff", "low", "high", "p", "differing", "ahead",
                           "behind", "code", "commit"]


def test_a_pair_says_on_how_many_questions_the_method_is_ahead_and_behind():
    # hybrid_rerank [1, 0, 0.5, 1] against hybrid [1, 1, 0.5, 0.5]: behind on Q1,
    # ahead on Q3, level on Q0 and Q2
    runs = {("toy", "fake", "hybrid_rerank"): rows([1.0, 0.0, 0.5, 1.0], KINDS),
            ("toy", "fake", "hybrid"): rows([1.0, 1.0, 0.5, 0.5], KINDS)}
    pairs = {(p["method"], p["baseline"], p["questions"], p["metric"]): p
             for p in summary.method_pairs(runs)}
    whole = pairs["hybrid_rerank", "hybrid", "all", "recall@5"]
    assert (whole["differing"], whole["ahead"], whole["behind"]) == (2, 1, 1)
    factoid = pairs["hybrid_rerank", "hybrid", "factoid", "recall@5"]
    assert (factoid["differing"], factoid["ahead"], factoid["behind"]) == (1, 0, 1)
    hops = pairs["hybrid_rerank", "hybrid", "multi-hop", "recall@5"]
    assert (hops["differing"], hops["ahead"], hops["behind"]) == (1, 1, 0)


def test_every_planned_pair_names_two_methods_and_none_repeats():
    assert len(set(summary.PAIRS)) == len(summary.PAIRS) == 14
    assert ("graph_expand", "hybrid_rerank_p80") in summary.PAIRS
    assert all(method != baseline for method, baseline in summary.PAIRS)


def test_link_expansion_is_compared_with_every_other_method():
    against = {baseline for method, baseline in summary.PAIRS if method == "graph_expand"}
    assert against == {"hybrid_rerank", "hybrid_rerank_p80", "graph_expand_outlinks", "bm25",
                       "hybrid", "parent_doc", "graph_ppr"}


def old_rows(run):
    """Rows written before the shown-context fields existed (stamped: since R1 a file
    without the code version is refused, see test_summary_provenance)."""
    return [{k: v for k, v in r.items() if not k.startswith("shown_")} for r in stamped(run)]


def test_rows_written_before_the_new_fields_are_summarised_with_a_note(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    for (corpus, embedder, method), run in RUNS.items():
        write_run(tmp_path / "raw", corpus, method, embedder, old_rows(run))
    summary.main()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == ("note: 2 of 2 retrieval files lack fields added later (shown_recall@5, "
                      "shown_complete@5). Their cells for these fields are left empty. "
                      "Rerun lrr.run_retrieval for: toy dense fake, toy hybrid fake")
    table = summary.retrieval_table(summary.load_retrieval())
    first = next(r for r in table if r["method"] == "dense" and r["questions"] == "all")
    assert (first["recall@5"], first["shown_recall@5"], first["shown_recall@5_low"],
            first["shown_recall@5_interval"]) == (0.5, None, None, None)
    names = sorted(p.name for p in (tmp_path / "summary").iterdir())
    assert names == ["retrieval.csv", "retrieval_pairs.csv", "retrieval_vs_dense.csv"]
    pairs = (tmp_path / "summary" / "retrieval_pairs.csv").read_text().splitlines()
    assert pairs[0] == ("corpus,embedder,method,baseline,questions,n,metric,diff,low,high,p,"
                        "differing,ahead,behind,code,commit")
    assert not any(",shown_recall@5," in line for line in pairs)


def test_a_file_with_the_new_fields_on_only_some_rows_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path)
    run = RUNS["toy", "fake", "dense"]
    write_run(tmp_path, "toy", "dense", "fake", [*stamped(run[:3]), *old_rows(run[3:])])
    with pytest.raises(ValueError, match="toy dense fake: 1 of 4 rows lack shown_recall@5"):
        summary.load_retrieval()


def test_old_and_new_files_of_one_corpus_are_refused_with_a_message_not_a_trace(
        tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    write_run(tmp_path / "raw", "toy", "dense", "fake", RUNS["toy", "fake", "dense"])
    write_run(tmp_path / "raw", "toy", "hybrid", "fake", stamped(RUNS["toy", "fake", "hybrid"]))
    with pytest.raises(SystemExit) as stop:
        summary.main()
    # Was "dense was written before chunking ... rerun it": since R1 a file without the
    # code version is refused on its own
    assert str(stop.value) == ("lrr.summary: toy__dense__fake.jsonl: rows lack code, commit, "
                               "the code version that wrote them; rerun lrr.run_retrieval for "
                               "toy fake")

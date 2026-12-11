import json

import pytest

from lrr.report import build as report
from lrr.report.build import Citations, as_json, cell, evidence, milliseconds, require


def test_sources_are_numbered_in_the_order_the_text_cites_them():
    citations = Citations({"a": {"text": "A", "url": "https://a.example"},
                           "b": {"text": "B", "url": "https://b.example"},
                           "c": {"text": "C", "url": "https://c.example"}})
    assert str(citations.cite("b")) == '<sup class="cite">[<a href="#src-b">1</a>]</sup>'
    assert str(citations.cite("a", "b")) == (
        '<sup class="cite">[<a href="#src-a">2</a>, <a href="#src-b">1</a>]</sup>')
    assert [(s["key"], s["number"], s["text"]) for s in citations.listed()] == [
        ("b", 1, "B"), ("a", 2, "A")]  # "c" was never cited, so it is not listed


def test_citing_a_source_that_is_not_listed_stops_the_build():
    with pytest.raises(KeyError, match="'nope' is not in report/sources.yaml"):
        Citations({}).cite("nope")


def test_table_cells_are_formatted_by_kind():
    row = {"m": "bm25", "v": 0.70049, "v_low": 0.651, "v_high": 0.749, "ms": 61.62, "n": 34400,
           "gap": -0.0251, "none": None}
    labels = {"bm25": "BM25 keyword"}
    assert cell(row, "m", "label", labels) == "BM25 keyword"
    assert cell(row, "v", "f3", labels) == "0.700"
    assert cell(row, "v", "ci", labels) == "0.700 (0.65 to 0.75)"
    assert cell(row, "ms", "ms", labels) == "61.6"
    assert cell(row, "n", "f0", labels) == "34,400"
    assert cell(row, "gap", "signed", labels) == "-0.025"
    assert (cell(row, "none", "text", labels), cell(row, "none", "f2", labels)) == ("", "n/a")


def test_latency_keeps_about_three_significant_digits():
    assert [milliseconds(v) for v in (0.029, 2.282, 12.73, 361.4, 1287.6)] == [
        "0.03", "2.28", "12.7", "361", "1,288"]


def test_a_claim_the_results_do_not_support_stops_the_build():
    assert require(True, "bm25 above dense") == ""
    with pytest.raises(AssertionError, match="no longer support this claim: bm25 above dense"):
        require(False, "bm25 above dense")


def test_embedded_json_cannot_close_its_script_element():
    text = str(as_json({"note": "</script><script>alert(1)</script>", "n": 1}))
    assert "</script>" not in text
    assert json.loads(text) == {"note": "</script><script>alert(1)</script>", "n": 1}


def test_evidence_markers_name_their_kind():
    assert str(evidence("measured")) == '<span class="ev ev-measured">Measured</span>'
    with pytest.raises(KeyError):
        evidence("guess")


def test_the_page_builds_from_the_results_on_disk_and_inlines_what_it_needs():
    data = report.load()
    if not (data["retrieval"] and data["bench_vectors"] and data["index_build"]):
        pytest.skip("no results on disk yet")
    html = report.build(data)
    assert html.startswith("<!DOCTYPE html>")
    assert "<title>LLM Retrieval Study</title>" in html
    assert html.count('<script src="https://cdn.jsdelivr.net/npm/') == 2  # d3 and Plot only
    assert 'id="report-data"' in html and "{{" not in html and "{%" not in html
    for name, _ in report.SECTIONS:
        assert f'<section id="{name}">' in html


def _lookup() -> report.Lookup:
    retrieval = [{"corpus": "vault-S", "embedder": "bge-base", "method": method,
                  "questions": "all", "recall@5": value}
                 for method, value in (("bm25", 0.7), ("dense", 0.5), ("hybrid", 0.6))]
    latency = [{"corpus": "vault-S", "embedder": "bge-base", "method": "hybrid", "p50_ms": 12.5},
               {"corpus": "musique", "embedder": "bge-base", "method": "hybrid", "p50_ms": 30.0}]
    pairs = [{"corpus": "vault-S", "embedder": "bge-base", "method": "graph_expand",
              "baseline": baseline, "questions": "all", "metric": "recall@5", "diff": diff}
             for baseline, diff in (("hybrid_rerank", 0.03), ("hybrid_rerank_p80", 0.01))]
    probe = [{"size": "XL", "store": "pgvector-hnsw", "variant": "ef40", "queries": queries,
              "recall@10": value}
             for queries, value in (("questions", 0.6), ("held-out chunks", 0.9))]
    return report.Lookup({"retrieval": retrieval, "retrieval_latency": latency,
                          "retrieval_pairs": pairs, "ann_probe": probe})


def test_sentences_can_quote_the_latency_pair_and_probe_tables():
    s = report.shortcuts(_lookup())
    assert s["lat"]("p50_ms", "hybrid") == 12.5
    assert s["lat"]("p50_ms", "hybrid", corpus="musique") == 30.0
    assert s["pair"]("diff", "graph_expand", "hybrid_rerank_p80") == 0.01
    assert s["pair"]("diff", "graph_expand", "hybrid_rerank") == 0.03
    assert s["probe"]("recall@10", "pgvector-hnsw", "ef40", "held-out chunks") == 0.9
    with pytest.raises(LookupError, match="0 rows"):
        s["pair"]("diff", "graph_expand", "dense")


def test_methods_can_be_ranked_so_a_superlative_is_checked_against_all_of_them():
    s = report.shortcuts(_lookup())
    assert s["ranked"]("recall@5") == [("dense", 0.5), ("hybrid", 0.6), ("bm25", 0.7)]
    with pytest.raises(LookupError, match="no retrieval rows"):
        s["ranked"]("recall@5", corpus="vault-XL")


def test_a_p_value_at_the_bootstrap_floor_is_not_printed_as_an_exact_number():
    # 10,000 draws cannot show a p below 2/10001, so the floor reads as a bound.
    render = report.FORMATS["p"]
    assert [render(v) for v in (0.00019998, 0.0009, 0.001, 0.0142, 0.5176, 1.0)] == [
        "< 0.001", "< 0.001", "0.001", "0.014", "0.518", "1.000"]


def test_a_sentence_can_ask_which_way_a_paired_interval_points():
    rows = [
        {"corpus": "vault-S", "embedder": "bge-base", "method": "rerank", "baseline": "hybrid",
         "questions": "all", "metric": "recall@5", "diff": 0.064, "low": 0.020, "high": 0.110},
        {"corpus": "vault-S", "embedder": "bge-base", "method": "links", "baseline": "rerank",
         "questions": "all", "metric": "recall@5", "diff": 0.006, "low": -0.034, "high": 0.044},
        {"corpus": "vault-S", "embedder": "bge-base", "method": "hybrid", "baseline": "bm25",
         "questions": "backlink", "metric": "recall@5", "diff": -0.345, "low": -0.583,
         "high": -0.131},
        {"corpus": "vault-S", "embedder": "bge-base", "method": "same", "baseline": "bm25",
         "questions": "all", "metric": "recall@5", "diff": 0.0, "low": 0.0, "high": 0.0},
    ]
    apart = report.shortcuts(report.Lookup({"retrieval_pairs": rows}))["apart"]
    assert apart("rerank", "hybrid") == 1      # the whole interval is above zero
    assert apart("links", "rerank") == 0       # the interval includes zero
    assert apart("hybrid", "bm25", questions="backlink") == -1
    assert apart("same", "bm25") == 0          # no question differs: not a difference
    with pytest.raises(LookupError):
        apart("links", "bm25")                 # a pair that was never computed


def test_a_page_for_release_refuses_results_from_uncommitted_or_unknown_code():
    clean = [{"code": "aaa", "tables": ["retrieval"], "dirty": False}]
    dirty = [*clean, {"code": "bbb+dirty.1", "tables": ["bench_vectors"], "dirty": True}]
    assert report.check_versions(clean, [], draft=False) == ""
    with pytest.raises(AssertionError, match=r"bench_vectors \(code bbb\+dirty\.1\): written "
                                             "from a tree with uncommitted changes"):
        report.check_versions(dirty, [], draft=False)
    with pytest.raises(AssertionError, match="retrieval_latency: rows with no code version"):
        report.check_versions(clean, ["retrieval_latency"], draft=False)
    with pytest.raises(AssertionError, match="no result table carries a code version"):
        report.check_versions([], [], draft=False)
    assert report.check_versions(dirty, ["retrieval_latency"], draft=True) == ""


def test_the_not_run_note_names_the_number_of_arms_the_code_has():
    from lrr.run_generation import ARMS

    text = (report.REPORT / "sections" / "generation.html.j2").read_text(encoding="utf-8")
    assert len(ARMS) == 16
    assert "The code for all sixteen arms is in the repository" in text


def test_every_template_compiles_even_the_sections_no_result_reaches_yet():
    # The answer sections render only once paid runs exist; a syntax error in them
    # would otherwise wait until then.
    env, _ = report.environment({"labels": {}, "short": {}, "environment": {},
                                 "musique_source": {}, "code_versions": [],
                                 "unstamped": []}, {})
    names = sorted(str(path.relative_to(report.REPORT))
                   for path in report.REPORT.rglob("*.j2"))
    assert len(names) >= 15 and "sections/generation_results.html.j2" in names
    for name in names:
        env.get_template(name)   # raises TemplateSyntaxError on a template that cannot parse


def test_a_sentence_can_ask_what_a_larger_vault_or_a_smaller_model_changed():
    rows = [
        {"method": "dense", "corpus": "vault-XL", "embedder": "bge-base",
         "base_corpus": "vault-S", "base_embedder": "bge-base", "questions": "all",
         "metric": "recall@5", "diff": -0.21, "low": -0.27, "high": -0.15},
        {"method": "bm25", "corpus": "vault-XL", "embedder": "bge-base",
         "base_corpus": "vault-S", "base_embedder": "bge-base", "questions": "all",
         "metric": "recall@5", "diff": -0.02, "low": -0.05, "high": 0.01},
        {"method": "dense", "corpus": "vault-S", "embedder": "bge-small",
         "base_corpus": "vault-S", "base_embedder": "bge-base", "questions": "all",
         "metric": "mrr", "diff": 0.03, "low": 0.01, "high": 0.05},
    ]
    s = report.shortcuts(report.Lookup({"retrieval_conditions": rows}))
    assert s["across"]("diff", "dense", "vault-XL") == -0.21
    assert s["moved"]("dense", "vault-XL") == -1       # lower on the larger vault
    assert s["moved"]("bm25", "vault-XL") == 0         # the interval includes zero
    assert s["moved"]("dense", "vault-S", embedder="bge-small", metric="mrr") == 1
    with pytest.raises(LookupError):
        s["moved"]("dense", "vault-L")                 # a condition that was not run


def test_a_cell_with_no_value_reads_not_available_in_every_number_format():
    # a line for an arm the spend cap kept from every row has no mean and no interval
    row = {"em": None, "em_low": None, "em_high": None}
    assert report.cell(row, "em", "ci", {}) == "n/a"
    for fmt in ("f0", "f3", "ms", "signed", "p"):
        assert report.cell(row, "em", fmt, {}) == "n/a"


def test_an_arm_counts_as_answered_only_when_a_question_has_a_row():
    line = {"corpus": "vault-S", "questions": "answerable", "em": 0.5}
    rows = [line | {"arm": "dense", "n": 160},
            # planned, and stopped by the spend cap before its first question
            line | {"arm": "closed_book", "n": 0, "em": None},
            line | {"arm": "dense", "corpus": "musique", "n": 0, "em": None}]
    s = report.shortcuts(report.Lookup({"generation": rows}))
    assert s["answered"]("dense") is True
    assert s["answered"]("closed_book") is False
    assert s["answered"]("dense", corpus="musique") is False
    assert s["answered"]("text2sql") is False            # an arm with no line at all


def test_the_two_note_shortcut_reads_one_family_of_one_method():
    line = {"corpus": "vault-S", "embedder": "bge-base", "method": "bm25", "n": 13}
    rows = [line | {"questions": "link-following/opaque", "start_top5": 2, "answer_top5": 1},
            line | {"questions": "link-following/alias", "start_top5": 13, "answer_top5": 4},
            line | {"questions": "link-following/opaque", "corpus": "vault-XL",
                    "start_top5": 12, "answer_top5": 0}]
    two = report.shortcuts(report.Lookup({"two_note": rows}))["two"]
    assert two("start_top5", "bm25") == 2
    assert two("start_top5", "bm25", "vault-XL") == 12
    assert two("answer_top5", "bm25", questions="link-following/alias") == 4
    with pytest.raises(LookupError, match="0 rows"):
        two("start_top5", "dense")


LANCE_INDEX = (
    "['IndexConfig(name=\"vector_idx\", index_type=\"IvfHnswSq\", columns=[\"vector\"], "
    "index_uuid=\"66ef6a10-9557-4abd-8041-448b590ac37c\", created_at=datetime.datetime(2026, 12, "
    "9, 8, 1, 29, 821068, tzinfo=datetime.timezone.utc), num_indexed_rows=34_400, "
    "num_unindexed_rows=0, size_bytes=33_364_912, num_segments=1, index_version=1, "
    "index_details={\'metric_type\': \'DOT\', \'hnsw\': {\'max_connections\': 20, "
    "\'construction_ef\': 300, \'max_level\': 7}, \'compression\': {\'type\': \'sq\', "
    "\'num_bits\': 8}})']; IVF partitions 1")


def test_a_store_s_index_report_is_cut_down_to_what_a_reader_needs():
    # LanceDB reports a whole config object, with an id and a timestamp of that one build
    assert report.cell({"index": LANCE_INDEX}, "index", "index", {}) == (
        "IvfHnswSq, 34,400 rows indexed, 0 not indexed; max_connections 20, "
        "construction_ef 300; IVF partitions 1")
    for plain in ("none, full scan", "status green, 8 segments, 34400 vectors indexed"):
        assert report.cell({"index": plain}, "index", "index", {}) == plain
    assert report.cell({"index": None}, "index", "index", {}) == ""
    assert "index" in report.TEXT        # a text cell is not set as a number


def _contrasts() -> list[dict]:
    line = {"embedder": "bge-base", "base_corpus": "vault-S", "base_embedder": "bge-base",
            "questions": "all", "metric": "recall@5", "n": 160}
    return [
        # link expansion's lead over the reranker grows on the largest vault
        line | {"method": "graph_expand", "baseline": "hybrid_rerank", "corpus": "vault-XL",
                "diff": 0.088, "low": 0.023, "high": 0.151, "p": 0.008},
        # hybrid's lead over BM25 shrinks on the middle vault
        line | {"method": "hybrid", "baseline": "bm25", "corpus": "vault-L",
                "diff": -0.05, "low": -0.09, "high": -0.01, "p": 0.02},
        # a smaller embedding model changes dense's lead by an amount the interval spans
        line | {"method": "dense", "baseline": "bm25", "corpus": "vault-S",
                "embedder": "bge-small", "diff": 0.01, "low": -0.02, "high": 0.04, "p": 0.6},
        # the same contrast on another metric, so the metric is part of the pick
        line | {"method": "graph_expand", "baseline": "hybrid_rerank", "corpus": "vault-XL",
                "metric": "mrr", "diff": 0.2, "low": 0.1, "high": 0.3, "p": 0.001},
        # the same contrast with each of the other three conditions changed alone, so
        # the embedder, the base corpus and the base embedder are each part of the pick
        line | {"method": "graph_expand", "baseline": "hybrid_rerank", "corpus": "vault-XL",
                "embedder": "bge-small", "diff": 0.06, "low": 0.0, "high": 0.12, "p": 0.05},
        line | {"method": "graph_expand", "baseline": "hybrid_rerank", "corpus": "vault-XL",
                "base_corpus": "vault-L", "diff": 0.04, "low": -0.01, "high": 0.09, "p": 0.1},
        line | {"method": "graph_expand", "baseline": "hybrid_rerank", "corpus": "vault-XL",
                "base_embedder": "bge-small", "diff": 0.07, "low": 0.01, "high": 0.13,
                "p": 0.03},
    ]


def test_a_sentence_can_quote_how_a_lead_differs_between_two_conditions():
    s = report.shortcuts(report.Lookup({"retrieval_contrasts": _contrasts()}))
    assert s["contrast"]("diff", "graph_expand", "hybrid_rerank", "vault-XL") == 0.088
    assert s["contrast"]("p", "graph_expand", "hybrid_rerank", "vault-XL", metric="mrr") == 0.001
    assert s["contrast"]("high", "dense", "bm25", "vault-S", embedder="bge-small") == 0.04
    where = ("diff", "graph_expand", "hybrid_rerank", "vault-XL")
    assert s["contrast"](*where, embedder="bge-small") == 0.06
    assert s["contrast"](*where, base="vault-L") == 0.04
    assert s["contrast"](*where, base_embedder="bge-small") == 0.07
    with pytest.raises(LookupError, match="0 rows"):
        s["contrast"]("diff", "graph_expand", "hybrid_rerank", "vault-L")


def test_a_sentence_can_ask_which_way_a_contrast_points():
    drift = report.shortcuts(report.Lookup({"retrieval_contrasts": _contrasts()}))["drift"]
    assert drift("graph_expand", "hybrid_rerank", "vault-XL") == 1   # the lead is larger
    assert drift("hybrid", "bm25", "vault-L") == -1                   # the lead is smaller
    assert drift("dense", "bm25", "vault-S", embedder="bge-small") == 0  # includes zero
    with pytest.raises(LookupError):
        drift("dense", "bm25", "vault-XL")                            # never computed


def test_the_drift_macro_prints_a_contrast_with_its_interval():
    data = {"labels": {}, "short": {}, "environment": {}, "musique_source": {},
            "code_versions": [], "unstamped": [], "retrieval_contrasts": _contrasts()}
    env, _ = report.environment(data, {})
    text = env.from_string('{% from "macros.html.j2" import drift %}'
                           '{{ drift("graph_expand", "hybrid_rerank", "vault-XL") }}|'
                           '{{ drift("hybrid", "bm25", "vault-L") }}').render()
    assert text == ("+0.088 (95% interval +0.023 to +0.151)|"
                    "-0.050 (95% interval -0.090 to -0.010)")


def _pairs() -> list[dict]:
    line = {"corpus": "vault-S", "embedder": "bge-base", "metric": "recall@5"}
    return [line | {"method": "graph_expand", "baseline": "hybrid_rerank",
                    "questions": "link-following/opaque", "n": 10, "diff": 0.3},
            line | {"method": "graph_expand", "baseline": "hybrid_rerank",
                    "questions": "all", "n": 40, "diff": 0.1},
            line | {"method": "same", "baseline": "bm25",
                    "questions": "link-following/opaque", "n": 10, "diff": 0.1},
            line | {"method": "same", "baseline": "bm25", "questions": "all", "n": 40,
                    "diff": 0.0}]


def test_a_sentence_can_say_how_much_of_a_difference_one_question_group_makes():
    share = report.shortcuts(report.Lookup({"retrieval_pairs": _pairs()}))["share"]
    # 0.3 over 10 questions is 3 of the 4 that 0.1 over 40 adds up to
    assert share("graph_expand", "hybrid_rerank", "link-following/opaque") == pytest.approx(0.75)
    assert share("graph_expand", "hybrid_rerank", "all") == pytest.approx(1.0)
    with pytest.raises(LookupError, match="the all-question difference is zero"):
        share("same", "bm25", "link-following/opaque")


def _loads() -> report.Lookup:
    def rows(*ranges: tuple[float, float]) -> list[dict]:
        return [{"load1_min": low, "load1_max": high} for low, high in ranges]
    return report.Lookup({"bench_vectors": rows((2.0, 5.0), (2.5, 4.0)),
                          "bench_lexical": rows((1.5, 4.0)),
                          "bench_graph": rows((3.0, 6.5)),
                          "retrieval_latency": rows((16.28, 17.67), (12.0, 19.5))})


def test_the_load_range_covers_the_storage_runs_or_the_tables_a_sentence_names():
    load_range = report.shortcuts(_loads())["load_range"]
    assert load_range() == (1.5, 6.5)
    assert load_range("retrieval_latency") == (12.0, 19.5)
    assert load_range("bench_vectors", "retrieval_latency") == (2.0, 19.5)


def test_tables_that_only_the_text_reads_stay_out_of_the_page_s_data():
    """The page inlines its data for the charts. The contrast, condition and
    against-dense tables feed sentences and table views only and weigh about 2 MB, and
    no chart draws the answer pair, evidence and hop tables either."""
    data = {"retrieval": [{"method": "bm25"}], "retrieval_contrasts": [{"method": "bm25"}],
            "retrieval_conditions": [{"method": "bm25"}],
            "retrieval_vs_dense": [{"method": "bm25"}], "generation": [{"arm": "bm25"}],
            "generation_pairs": [{"arm": "bm25"}], "generation_evidence": [{"arm": "bm25"}],
            "generation_hops": [{"arm": "bm25"}], "labels": {"bm25": "BM25"}}
    assert report.embedded(data) == {"retrieval": [{"method": "bm25"}],
                                     "generation": [{"arm": "bm25"}],
                                     "labels": {"bm25": "BM25"}}
    assert report.TEXT_ONLY == ("retrieval_contrasts", "retrieval_conditions",
                                "retrieval_vs_dense", "generation_pairs",
                                "generation_evidence", "generation_hops")


def test_no_chart_reads_a_table_that_the_page_leaves_out():
    scripts = "\n".join((report.REPORT / name).read_text(encoding="utf-8")
                        for name in report.SCRIPTS)
    templates = "\n".join(path.read_text(encoding="utf-8")
                          for path in sorted((report.REPORT / "sections").glob("*.j2")))
    for table in report.TEXT_ONLY:
        assert table not in scripts, f"a chart script reads {table}, which is not embedded"
        # a chart is told its table through data-args, written as "table": "name"
        assert f'"table": "{table}"' not in templates
        assert f"table='{table}'" not in templates


def test_follow_up_tables_stay_out_of_the_inlined_data_unless_a_chart_draws_them(monkeypatch):
    data = {"retrieval": [{"method": "bm25"}], "next_tables": ["next_a__quality", "next_a__sweep"],
            "next_a__quality": [{"method": "x"}], "next_a__sweep": [{"beta": 1.0}]}
    assert report.embedded(data) == {"retrieval": [{"method": "bm25"}],
                                     "next_tables": ["next_a__quality", "next_a__sweep"]}
    monkeypatch.setattr(report, "CHARTED_NEXT", ("next_a__sweep",))
    assert report.embedded(data)["next_a__sweep"] == [{"beta": 1.0}]
    assert "next_a__quality" not in report.embedded(data)


def test_the_follow_up_section_has_a_part_for_each_of_the_nine_items():
    assert [slug for slug, _ in report.FOLLOWUPS] == [
        "real_vault", "same_subject", "link_rank", "embed_gap", "pg_bm25", "global_q",
        "store_ops", "judge_cal", "router"]
    for slug, _ in report.FOLLOWUPS:
        assert (report.REPORT / "sections" / f"followup_{slug}.html.j2").exists(), slug
    assert ("followups", "Follow-up experiments") in report.SECTIONS
    names = [name for name, _ in report.SECTIONS]
    assert names.index("followups") == names.index("next") - 1


def test_the_follow_up_section_renders_before_any_follow_up_has_run():
    data = {"labels": {}, "short": {}, "environment": {}, "musique_source": {},
            "code_versions": [], "unstamped": [], "next_tables": []}
    env, _ = report.environment(data, {})
    html = env.get_template("sections/followups.html.j2").render()
    for number, (slug, title) in enumerate(report.FOLLOWUPS, start=1):
        assert f'<h3 id="followup-{slug}">{number}. {title}</h3>' in html
    assert html.count("No result of this follow-up is in this edition yet.") == 9

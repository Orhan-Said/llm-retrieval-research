import pytest

from lrr.report import data as report_data
from lrr.report.data import Lookup, read_table, typed


def test_cells_become_numbers_and_empty_cells_stay_missing():
    assert typed("12") == 12 and isinstance(typed("12"), int)
    assert typed("0.25") == 0.25
    assert typed("") is None
    assert typed("pgvector-hnsw") == "pgvector-hnsw"
    assert typed("1e3") == 1000.0


def test_a_missing_summary_is_an_empty_table_not_an_error(tmp_path):
    assert read_table(tmp_path / "nothing.csv") == []
    (tmp_path / "t.csv").write_text("store,p50_ms,errors\nqdrant,2.5,0\nnumpy,,3\n")
    assert read_table(tmp_path / "t.csv") == [
        {"store": "qdrant", "p50_ms": 2.5, "errors": 0},
        {"store": "numpy", "p50_ms": None, "errors": 3}]


def test_lookup_returns_exactly_one_value_or_fails():
    look = Lookup({"t": [{"store": "a", "size": "S", "ms": 1.5},
                         {"store": "a", "size": "L", "ms": 9.0},
                         {"store": "b", "size": "S", "ms": None}]})
    assert look.pick("t", "ms", store="a", size="L") == 9.0
    assert look.has("t", store="b") and not look.has("t", store="c")
    with pytest.raises(LookupError, match="2 rows"):
        look.pick("t", "ms", store="a")
    with pytest.raises(LookupError, match="0 rows"):
        look.pick("t", "ms", store="c")
    with pytest.raises(LookupError, match="ms is empty"):
        look.pick("t", "ms", store="b")


def test_every_arm_and_question_type_has_a_display_name():
    from lrr.run_generation import ARMS

    for name in (*ARMS, "factoid", "multi-hop", "cross-note", "link-following", "unanswerable"):
        assert name in report_data.LABELS, name


def test_load_reads_the_summaries_that_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(report_data, "SUMMARY", tmp_path / "summary")
    monkeypatch.setattr(report_data, "ROOT", tmp_path)
    (tmp_path / "summary").mkdir()
    (tmp_path / "summary" / "retrieval.csv").write_text("method,recall@5\nbm25,0.7\n")
    loaded = report_data.load()
    assert loaded["retrieval"] == [{"method": "bm25", "recall@5": 0.7}]
    assert loaded["generation"] == [] and loaded["ann_probe"] == [] and loaded["environment"] == {}


def test_load_reads_the_pair_latency_and_probe_summaries(tmp_path, monkeypatch):
    monkeypatch.setattr(report_data, "SUMMARY", tmp_path)
    monkeypatch.setattr(report_data, "ROOT", tmp_path)
    (tmp_path / "retrieval_pairs.csv").write_text(
        "method,baseline,questions,diff,p\ngraph_expand,hybrid_rerank,all,0.017,0.4\n")
    (tmp_path / "retrieval_latency.csv").write_text("method,rounds,p50_ms\nbm25,5,0.8\n")
    (tmp_path / "ann_probe.csv").write_text(
        "size,store,variant,queries,builds,recall@10\nXL,qdrant-hnsw,default,questions,3,0.91\n")
    loaded = report_data.load()
    assert loaded["retrieval_pairs"] == [{"method": "graph_expand", "baseline": "hybrid_rerank",
                                          "questions": "all", "diff": 0.017, "p": 0.4}]
    assert loaded["retrieval_latency"] == [{"method": "bm25", "rounds": 5, "p50_ms": 0.8}]
    assert loaded["ann_probe"] == [{"size": "XL", "store": "qdrant-hnsw", "variant": "default",
                                    "queries": "questions", "builds": 3, "recall@10": 0.91}]


def test_every_retrieval_method_store_and_probe_query_kind_has_a_display_name():
    from lrr.bench import probe_ann
    from lrr.run_retrieval import registry

    names = (*registry("vault-S", "bge-base"), probe_ann.QUESTIONS, probe_ann.HELD_OUT, probe_ann.IN_INDEX)
    missing = [name for name in names if name not in report_data.LABELS]
    assert missing == []


def test_question_counts_match_the_committed_question_sets():
    from lrr.report.data import question_counts

    counts = {(row["set"], row["questions"]): row for row in question_counts()}
    assert counts["vault", "all"] == {"set": "vault", "questions": "all", "n": 180,
                                      "with_evidence": 160, "over_five": 5, "folded": 0,
                                      "alias_in_question": 10, "sql_friendly": 43}
    assert counts["vault", "unanswerable"]["with_evidence"] == 0
    assert counts["vault", "cross-note"]["sql_friendly"] == 24
    assert [counts["musique", kind]["n"] for kind in ("all", "2hop", "3hop", "4hop")] == [150, 70, 50, 30]


def test_link_following_questions_are_counted_by_family():
    from lrr.report.data import question_counts

    counts = {(row["set"], row["questions"]): row["n"] for row in question_counts()}
    families = {kind: n for (name, kind), n in counts.items() if kind.startswith("link-following/")}
    assert families == {"link-following/backlink": 14, "link-following/opaque": 13,
                        "link-following/alias": 13}
    assert sum(families.values()) == counts["vault", "link-following"]


def test_the_public_slice_names_the_copy_it_was_read_from(tmp_path, monkeypatch):
    monkeypatch.setattr(report_data, "SUMMARY", tmp_path / "summary")
    assert report_data.load()["musique_source"] == {
        "repo": "bdsaglam/musique", "revision": "22873a405dd809893b22ada0b499299fb612d2df",
        "file": "musique_ans_v1.0_dev.jsonl"}


def step(corpus: str, name: str, items: int, size: int = 0) -> dict:
    return {"corpus": corpus, "embedder": "bge-base", "kind": "step", "name": name,
            "items": items, "bytes": size}


def test_a_corpus_without_links_has_no_link_count(monkeypatch):
    # The index build measures a link graph for a vault only; the public Wikipedia set
    # has none, and its row must not stop the report.
    monkeypatch.setattr(report_data, "vault_tokens", lambda _name: 1000)
    rows = [step("vault-S", "read", 395, 233_270), step("vault-S", "chunk", 430),
            step("vault-S", "chunk_small", 1631), step("vault-S", "link_graph", 1558),
            step("musique", "read", 2655, 1_400_000), step("musique", "chunk", 2700),
            step("musique", "chunk_small", 9000)]
    by_name = {row["corpus"]: row for row in report_data.corpora(rows)}
    assert by_name["vault-S"]["links"] == 1558
    assert by_name["musique"]["links"] is None
    assert by_name["musique"]["notes"] == 2655 and by_name["musique"]["megabytes"] == 1.4


def test_load_can_read_another_results_folder(tmp_path):
    # Drafting the page against a copy of the results must not need the repository's own.
    (tmp_path / "summary").mkdir()
    (tmp_path / "summary" / "retrieval.csv").write_text("method,recall@5\nbm25,0.7\n")
    (tmp_path / "environment.json").write_text('{"python": "3.12"}')
    loaded = report_data.load(tmp_path)
    assert loaded["retrieval"] == [{"method": "bm25", "recall@5": 0.7}]
    assert loaded["environment"] == {"python": "3.12"}


def test_every_retrieval_method_has_a_short_name_for_narrow_chart_axes(tmp_path):
    from lrr.run_retrieval import registry

    for name in registry("vault-S", "bge-base"):
        assert 0 < len(report_data.SHORT[name]) <= 24, name
    assert report_data.SHORT["hybrid_rerank_p80"] == "Reranker, pool of 80"
    assert report_data.load(tmp_path)["short"] == report_data.SHORT


def test_question_counts_say_how_many_questions_cannot_be_complete_at_five():
    # A question with more than five evidence groups cannot have every group in the
    # top five, so complete@5 has a ceiling below 1 for its type.
    from lrr.report.data import question_counts

    counts = {(row["set"], row["questions"]): row for row in question_counts()}
    assert counts["vault", "cross-note"]["over_five"] == 5
    assert counts["vault", "all"]["over_five"] == 5
    assert counts["vault", "multi-hop"]["over_five"] == 0
    assert counts["musique", "all"]["over_five"] == 0


def test_question_counts_say_how_many_reference_answers_the_folding_touches():
    # Accents and Unicode dashes are folded before a span answer is compared; the
    # report states how many reference answers that changes.
    from lrr.report.data import question_counts

    counts = {(row["set"], row["questions"]): row for row in question_counts()}
    assert counts["musique", "all"]["folded"] == 4
    assert counts["vault", "all"]["folded"] == 0


def test_question_counts_say_how_many_questions_have_an_alias_made_of_question_words():
    # MuSiQue's aliases are used as shipped. Where an alias consists only of words
    # the question itself contains ("in" for India), repeating the question can score.
    from lrr.report.data import question_counts

    counts = {(row["set"], row["questions"]): row for row in question_counts()}
    assert counts["musique", "all"]["alias_in_question"] == 6
    # the vault's cases: eight questions that ask which of several named candidates
    # is first, and two factoids whose meeting title contains the project's name
    assert counts["vault", "cross-note"]["alias_in_question"] == 8
    assert counts["vault", "factoid"]["alias_in_question"] == 2
    assert counts["vault", "all"]["alias_in_question"] == 10


def test_version_stamps_stay_text_when_a_table_is_read(tmp_path):
    # A code or commit made only of digits must not turn into a number: "0123456"
    # would lose its zero and "1e45678" would become infinity.
    path = tmp_path / "t.csv"
    path.write_text("method,n,recall@5,code,commit,questions_sha\n"
                    "bm25,160,0.5,1234567890,0123456,1e45678\n"
                    "dense,160,,82c5e92756+dirty.0a1b2c3d,a153378,\n", encoding="utf-8")
    first, second = report_data.read_table(path)
    assert first == {"method": "bm25", "n": 160, "recall@5": 0.5, "code": "1234567890",
                     "commit": "0123456", "questions_sha": "1e45678"}
    assert second["code"] == "82c5e92756+dirty.0a1b2c3d"
    assert (second["recall@5"], second["questions_sha"]) == (None, None)


def test_the_code_versions_behind_the_result_tables_are_listed_with_their_tables():
    data = {name: [] for name in report_data.TABLES}
    data["retrieval"] = [{"code": "aaa"}, {"code": "aaa|bbb"}]
    data["bench_vectors"] = [{"code": "bbb+dirty.12345678"}]
    data["retrieval_latency"] = [{"code": None}, {"code": "aaa"}]   # one row without a stamp
    data["costs"] = [{"usd": 1.0}]                                   # not a stamped table
    assert report_data.code_versions(data) == [
        {"code": "aaa", "tables": ["retrieval", "retrieval_latency"], "dirty": False},
        {"code": "bbb", "tables": ["retrieval"], "dirty": False},
        {"code": "bbb+dirty.12345678", "tables": ["bench_vectors"], "dirty": True}]
    assert report_data.unstamped(data) == ["retrieval_latency"]


def test_a_code_that_names_no_version_counts_as_no_stamp():
    # lrr.summary_generation writes "unrecorded" for rows from before the stamp, and
    # lrr.retrieval.provenance writes "unknown" when git fails: neither names code.
    data = {name: [] for name in report_data.TABLES}
    data["generation"] = [{"code": "aaa|unrecorded"}, {"code": "aaa"}]
    data["retrieval"] = [{"code": "unknown"}]
    data["bench_graph"] = [{"code": "ccc"}]
    assert report_data.code_versions(data) == [
        {"code": "aaa", "tables": ["generation"], "dirty": False},
        {"code": "ccc", "tables": ["bench_graph"], "dirty": False}]
    assert report_data.unstamped(data) == ["retrieval", "generation"]


def test_a_true_or_false_cell_is_read_as_a_boolean_not_a_string():
    # csv writes Python booleans as "True" and "False"; left as text, "False" is truthy
    # and a sentence guarded by `if row.complete` would hold for an incomplete run.
    assert report_data.typed("True") is True
    assert report_data.typed("False") is False
    assert report_data.typed("true") == "true"   # only what csv itself writes
    assert report_data.typed("0") == 0 and report_data.typed("0") is not False


def test_the_contrast_table_is_read_and_its_code_version_checked(tmp_path):
    assert "retrieval_contrasts" in report_data.TABLES
    assert "retrieval_contrasts" in report_data.STAMPED
    (tmp_path / "summary").mkdir()
    (tmp_path / "summary" / "retrieval_contrasts.csv").write_text(
        "method,baseline,corpus,embedder,base_corpus,base_embedder,questions,n,metric,"
        "diff,low,high,p,differing,code,commit\n"
        "graph_expand,hybrid_rerank,vault-XL,bge-base,vault-S,bge-base,all,160,recall@5,"
        "0.088,0.023,0.151,0.008,21,aaa+dirty.1,c927d44\n", encoding="utf-8")
    loaded = report_data.load(tmp_path)
    assert loaded["retrieval_contrasts"] == [
        {"method": "graph_expand", "baseline": "hybrid_rerank", "corpus": "vault-XL",
         "embedder": "bge-base", "base_corpus": "vault-S", "base_embedder": "bge-base",
         "questions": "all", "n": 160, "metric": "recall@5", "diff": 0.088, "low": 0.023,
         "high": 0.151, "p": 0.008, "differing": 21, "code": "aaa+dirty.1",
         "commit": "c927d44"}]
    assert {"code": "aaa+dirty.1", "tables": ["retrieval_contrasts"], "dirty": True} in (
        loaded["code_versions"])
    assert report_data.load(tmp_path / "absent")["retrieval_contrasts"] == []


def test_follow_up_tables_are_read_by_what_is_on_disk(tmp_path):
    summary = tmp_path / "summary"
    summary.mkdir()
    (summary / "next_link_rank__quality.csv").write_text(
        "method,recall@5,code,commit\nlink_bonus,0.75,0123456789,abc1234\n")
    (summary / "next_pg_bm25__lexical.csv").write_text("store,code,commit\nparadedb,,abc\n")
    (summary / "nextdoor.csv").write_text("x\n1\n")  # not a follow-up table
    loaded = report_data.load(tmp_path)
    assert loaded["next_tables"] == ["next_link_rank__quality", "next_pg_bm25__lexical"]
    assert loaded["next_link_rank__quality"] == [
        {"method": "link_bonus", "recall@5": 0.75, "code": "0123456789", "commit": "abc1234"}]
    assert "nextdoor" not in loaded
    # their code versions are listed with the others, and a missing stamp is reported
    assert {"code": "0123456789", "tables": ["next_link_rank__quality"],
            "dirty": False} in loaded["code_versions"]
    assert loaded["unstamped"] == ["next_pg_bm25__lexical"]


def test_a_follow_up_that_has_not_run_has_no_table_and_the_lookup_can_ask(tmp_path):
    loaded = report_data.load(tmp_path)
    assert loaded["next_tables"] == []
    look = report_data.Lookup(loaded | {"next_router__routing": [{"router": "rule"}]})
    assert look.has_table("next_router__routing") is True
    assert look.has_table("next_router__ceiling") is False
    assert look.has_table("retrieval") is False  # present but empty: nothing to show

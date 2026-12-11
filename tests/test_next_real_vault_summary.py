"""The real-vault summary tables: verdicts read the unadjusted paired interval, the two
primary comparisons get Holm's p and the pre-registered mde80, one table holds one
code version, and the protocol funnel says whether every model came from one vendor."""

import pytest

from lrr.next.real_vault import summary

V1 = {"code": "aaaa111111", "commit": "abc1234"}
V2 = {"code": "bbbb222222", "commit": "def5678"}


def rows(scores, code=V1, method="m"):
    return [{"id": f"Q{i:02d}", "type": "factoid", "family": "factoid", "method": method,
             "answer_in_code": i == 0, "recall@5": s, "complete@5": s, "mrr": s,
             "shown_passage_recall@5": s, **code} for i, s in enumerate(scores)]


def test_a_single_win_of_three_is_not_measurable():
    line = summary.pair_row(rows([1, 0, 1]), rows([0, 0, 1]), "recall@5")
    assert {k: line[k] for k in ("diff", "low", "differing", "ahead", "behind", "verdict")} == {
        "diff": 0.333333, "low": 0.0, "differing": 1, "ahead": 1, "behind": 0,
        "verdict": "not measurable"}


@pytest.mark.parametrize(("wins", "low", "verdict"), [(3, 0.0, "not measurable"),
                                                      (4, 0.033333, "ahead")])
def test_four_one_sided_wins_of_thirty_are_the_floor(wins, low, verdict):
    line = summary.pair_row(rows([1] * wins + [0] * (30 - wins)), rows([0] * 30), "recall@5")
    assert (line["low"], line["verdict"]) == (low, verdict)
    behind = summary.pair_row(rows([0] * 30), rows([1] * wins + [0] * (30 - wins)), "recall@5")
    assert behind["verdict"] == ("behind" if verdict == "ahead" else verdict)


def test_rows_of_two_code_versions_are_refused():
    runs = {("primary", "2", "bm25"): rows([1, 0]), ("primary", "2", "dense"): rows([1, 1], V2)}
    with pytest.raises(ValueError, match="more than one code version"):
        summary.retrieval_table(runs)
    with pytest.raises(ValueError, match="more than one code version"):
        summary.pairs_table(runs, [])


def test_primary_pairs_carry_holm_p_and_the_reference_mde80():
    runs = {("primary", "2", m): rows(s, method=m) for m, s in (
        ("bm25", [1, 1, 0]), ("dense", [0, 1, 0]), ("graph_expand", [1, 1, 1]),
        ("hybrid_rerank", [1, 1, 1]))}
    # The reference row is the one at the counts the v2 file has, not the planned 30.
    reference = {"method": "bm25", "baseline": "dense", "source": "vault-S",
                 "mapping": "multi-hop", "metric": "recall@5"}
    power = [{**reference, "counts": "plan", "n": 30, "mde80": 0.186},
             {**reference, "counts": "v2", "n": 26, "mde80": 0.21},
             {**reference, "counts": "v2", "mapping": "opaque", "n": 26, "mde80": 0.2}]
    table = summary.pairs_table(runs, power)
    primary = [r for r in table if r["primary"]]
    assert [(r["method"], r["baseline"]) for r in primary] == [
        ("bm25", "dense"), ("graph_expand", "hybrid_rerank")]
    assert [r["mde80"] for r in primary] == [0.21, None]
    assert primary[1]["p_holm"] == 1.0 and primary[0]["p_holm"] >= primary[0]["p"]
    assert all("p_holm" not in r for r in table if not r["primary"])
    subsets = {r["questions"] for r in table}
    assert subsets == {"all", "type:factoid", "family:factoid", "not_in_code"}


def test_retrieval_cells_and_the_subset_without_code_answers():
    table = summary.retrieval_table({("nocode", "2", "bm25"): rows([1, 0, 1])})
    by = {r["questions"]: r for r in table}
    assert (by["all"]["n"], by["all"]["recall@5"]) == (3, 0.666667)
    assert (by["not_in_code"]["n"], by["not_in_code"]["recall@5"]) == (2, 0.5)
    assert by["all"]["recall@5_interval"] == "wilson"
    assert by["all"]["pool_recall"] is None


def protocol_rows(vendors):
    slot = {"record": "slot", "subtype": "note/fact", "status": "kept", "category": None,
            "writer_attempts": 1, "spans_rejected": 1, "quotes_rejected": 0, "comparers": 0,
            "added_challenger": 1, **V1}
    dropped = {**slot, "status": "discarded", "category": "failed_answerer",
               "added_challenger": 0}
    question = {"record": "question", "version": "2", "subtype": "note/fact",
                "answer_in_code": False, "index_linkers": 0, "linkers": 0,
                "writer_model": "w", "checker_models": "a c", "vendors": vendors, **V1}
    return [slot, dropped, question, {**question, "version": "1"}]


def test_the_protocol_funnel_and_the_one_vendor_row():
    table = summary.protocol_table(protocol_rows("anthropic"))
    fact = table[0]
    assert (fact["drafted"], fact["failed_answerer"], fact["kept_v1"], fact["kept"],
            fact["added_challenger"], fact["spans_rejected"]) == (2, 1, 1, 1, 1, 2)
    last = table[-1]
    assert (last["type"], last["kept"], last["writer_models"], last["checker_models"],
            last["same_vendor"]) == ("all", 1, "w", "a c", True)
    assert summary.protocol_table(protocol_rows("anthropic other"))[-1]["same_vendor"] is False


def test_the_located_subset_keeps_questions_whose_every_group_was_found():
    # In nocode a span inside a removed fence cannot be found, so the passage measure
    # is read again on the questions whose every group still has a span.
    found = [{**r, "groups": 2, "passage_groups": g}
             for r, g in zip(rows([1, 0, 1]), [2, 1, 2], strict=True)]
    by = {r["questions"]: r for r in summary.retrieval_table({("nocode", "2", "bm25"): found})}
    assert (by["passage_located"]["n"], by["passage_located"]["recall@5"]) == (2, 1.0)


@pytest.fixture
def raw_folder(tmp_path, monkeypatch):
    from lrr.next import common

    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")

    def put(name, part, **extra):
        common.write_rows("real_vault", name, [{**r, **extra} for r in part])
    return put


RUN = {"run_at": "2026-12-09T10:00:00", "questions_version": "2", "questions_sha": "s1"}


def test_the_summary_refuses_raw_files_of_two_final_runs(raw_folder):
    raw_folder("tasks-docs__primary__q2__bm25", rows([1, 0]), **RUN)
    raw_folder("corpus", [{"corpus": "tasks-docs", **V1}], run_at="2026-12-08T09:00:00")
    with pytest.raises(ValueError, match="more than one final run"):
        summary.tables()


def test_the_summary_refuses_code_versions_mixed_across_tables(raw_folder):
    raw_folder("tasks-docs__primary__q2__bm25", rows([1, 0]), **RUN)
    raw_folder("corpus", [{"corpus": "tasks-docs", **V2}], run_at=RUN["run_at"])
    with pytest.raises(ValueError, match="more than one code version"):
        summary.tables()


def test_the_summary_refuses_two_question_files_of_one_version(raw_folder):
    raw_folder("tasks-docs__primary__q2__bm25", rows([1, 0]), **RUN)
    raw_folder("tasks-docs__nocode__q2__bm25", rows([1, 0]), **{**RUN, "questions_sha": "s2"})
    with pytest.raises(ValueError, match="version 2 was scored against 2 question files"):
        summary.tables()
    raw_folder("tasks-docs__nocode__q2__bm25", rows([1, 0]), **RUN)
    assert len(summary.tables()["retrieval"]) == 8

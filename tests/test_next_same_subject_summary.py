"""The decision rule, the per-question measures, the subsets and the summary tables of
the same_subject follow-up (lrr.next.same_subject.decision, measures, subsets, tables,
tables_more, summary)."""

import pytest
from next_same_subject_toy import V1, retrieval

from lrr.corpus import load_questions
from lrr.next import common
from lrr.next.same_subject import decision, measures, subsets, summary, tables, tables_more
from lrr.next.same_subject.build import S_ROOT
from lrr.next.same_subject.plan import project_titles, read_notes


def test_change_follows_the_rule():
    assert decision.change({"diff": -0.1, "low": -0.15, "high": -0.05}, 0.01, 0.045) == "shrinks"
    assert decision.change({"diff": 0.1, "low": 0.05, "high": 0.15}, 0.01, 0.045) == "grows"
    assert decision.change({"diff": 0, "low": -0.03, "high": 0.02}, 0.6, 0.045) == (
        "within margin")
    assert decision.change({"diff": 0, "low": -0.08, "high": 0.03}, 0.3, 0.045) == (
        "inconclusive")
    # Below zero, but the Holm-adjusted p is not below 0.05.
    assert decision.change({"diff": -0.05, "low": -0.08, "high": -0.01}, 0.08, 0.045) == (
        "inconclusive")


def test_lead_state():
    assert decision.lead_state({"low": 0.01, "high": 0.2}) == "ahead"
    assert decision.lead_state({"low": -0.2, "high": -0.01}) == "behind"
    assert decision.lead_state({"low": -0.01, "high": 0.01}) == "not measurable"


def test_holm_over_two():
    assert common.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])


def test_contrast_of_the_toy_lead():
    runs = tables.runs_of(retrieval())
    rows = tables.contrasts_lines(runs)
    (all_q,) = [r for r in rows if r["questions"] == "all" and r["metric"] == "recall@5"]
    assert (all_q["corpus"], all_q["base_corpus"]) == ("vault-mention-text-XL", "vault-XL")
    assert all_q["diff"] == 0.5
    assert (all_q["role"], all_q["margin"]) == ("decision", 0.045)
    (opaque,) = [r for r in rows if r["questions"] == "link-following/opaque"
                 and r["metric"] == "recall@5"]
    assert opaque["diff"] == 0.0
    assert opaque["role"] == "decision"
    assert opaque["margin"] == 0.365


def test_decision_rows_need_both_subsets_and_adjust_two_p_values():
    runs = tables.runs_of(retrieval())
    pairs = tables.pairs_lines(runs)
    contrasts = tables.contrasts_lines(runs)
    rows = decision.decide(contrasts, pairs)
    assert [(r["label"], r["questions"]) for r in rows] == [
        ("vault-mention-text-XL", "all"), ("vault-mention-text-XL", "link-following/opaque")]
    # Both leads are paired bootstraps of two questions; Holm doubles the smaller p.
    raw = sorted(r["p"] for r in rows)
    assert sorted(r["p_holm"] for r in rows) == pytest.approx(
        [min(1.0, 2 * raw[0]), max(min(1.0, 2 * raw[0]), raw[1])])
    opaque = rows[1]
    assert (opaque["change_diff"], opaque["lead_diff"], opaque["change"]) == (
        0.0, 0.0, "within margin")
    held = tables.with_holm(contrasts, rows)
    assert sorted(r["p_holm"] for r in held if r["role"] == "decision") == sorted(
        r["p_holm"] for r in rows)
    assert {r["p_holm"] for r in held if r["role"] == "descriptive"} == {None}
    assert decision.decide(contrasts[:0], pairs) == []


def test_carrier_counts():
    found = measures.carrier_counts(
        {"docs": ["Aside 00001", "Project Vluho", "Aside 00002"]},
        {"Aside 00001": "Project Vluho", "Aside 00002": "Project Giapu"}, {"Project Vluho"})
    assert found == {"carrier_top5": 2, "same_name_top5": 1, "carrier_pool": None}


def test_start_seeded_and_budget_cut():
    question = {"evidence": [["Project Vluho"], ["INC-1083"]]}
    row = {"method": "graph_expand", "trace": {"seeds": ["Project Vluho"]},
           "linked_recall": 1.0, "pool_recall": 0.5}
    assert measures.start_seeded(row, question) is True
    assert measures.start_seeded({"method": "bm25", "docs": []}, question) is None
    assert measures.budget_cut(row) == 0.5
    assert measures.budget_cut({"pool_recall": 0.5}) is None
    named = measures.named_projects({"question": "Who facilitated the Fuciar sync meeting?"},
                                    ["Project Fuciar", "Project Vluho"])
    assert named == {"Project Fuciar"}


def test_subsets_of_the_real_question_file():
    ids = subsets.codeword_ids(load_questions("vault-S"), project_titles(read_notes(S_ROOT)))
    assert [len(ids[s]) for s in subsets.SUBSETS] == [44, 28, 16, 13, 103]
    assert "F004" in ids["codeword/meeting"]
    assert "X029" in ids["codeword/meeting"]
    assert "L001" in ids["project-word"]
    assert "L015" in ids["codeword/project"]


def test_subset_rows_of_the_toy():
    runs = tables.runs_of(retrieval())
    ids = {"codeword": ["L015"], "codeword/project": ["L015"], "codeword/meeting": [],
           "project-word": [], "control": ["F001"]}
    rows = tables_more.subsets_lines(runs, ids)
    lead = [r for r in rows if r["kind"] == "lead" and r["subset"] == "control"
            and r["corpus"] == "vault-mention-text-XL"]
    assert [(r["n"], r["diff"]) for r in lead] == [(1, 1.0)]
    moved = [r for r in rows if r["kind"] == "contrast" and r["subset"] == "codeword"]
    assert [(r["base_corpus"], r["diff"]) for r in moved] == [("vault-XL", 0.0)]
    assert not [r for r in rows if r["subset"] == "codeword/meeting"]


def test_two_note_counts_carriers_and_seeds():
    runs = tables.runs_of(retrieval())
    questions = {q["id"]: q for q in load_questions("vault-S")}
    rows = tables_more.two_note_lines(runs, questions,
                                      {"vault-mention-text-XL": {"Aside 00002": "Project Vluho"}})
    (ge,) = [r for r in rows if r["corpus"] == "vault-mention-text-XL"
             and r["method"] == "graph_expand"]
    assert (ge["n"], ge["start_top5"], ge["start_seeded"], ge["carrier_top5"],
            ge["same_name_top5"], ge["carrier_pool"]) == (1, 0, 1, 1, 1, 0)
    (hr,) = [r for r in rows if r["corpus"] == "vault-XL" and r["method"] == "hybrid_rerank"]
    assert (hr["start_top5"], hr["answer_top5"], hr["start_seeded"], hr["answer_pool"]) == (
        1, 1, None, 1)


def test_vaults_rows_flatten_mentions_by_type():
    row = {"label": "vault-mention-text-T", "size": "T", "chunks": 602, "mentions": 3,
           "mentions_by_type": {"person": 2, "log": 1}, "mentions_by_project": {"x": 3},
           "at": "t", "load1": 1.0, **V1}
    (line,) = tables_more.vaults_lines([row], {"vault-S": 430})
    assert line["mentions_person"] == 2
    assert line["mentions_incident"] == 0
    assert line["chunks_vs_published"] == 602 / 430
    assert "mentions_by_project" not in line and "at" not in line


def test_rows_of_two_code_versions_or_a_dirty_tree_are_refused():
    rows = retrieval()
    mixed = {"retrieval": rows, "vaults": [{**rows[0], "code": "codeB"}]}
    with pytest.raises(ValueError, match="more than one code version"):
        summary.check_code(mixed, dev=False)
    dirty = {"retrieval": [{**r, "code": "codeA+dirty.1"} for r in rows]}
    with pytest.raises(ValueError, match="uncommitted"):
        summary.check_code(dirty, dev=False)
    assert summary.check_code(dirty, dev=True)["code"] == "codeA+dirty.1"


def test_summary_stops_when_no_corpus_finished(tmp_path, monkeypatch):
    # Retrieval files without reproduce or vaults rows: every step stopped partway.
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    by_file: dict[str, list[dict]] = {}
    for row in retrieval():
        by_file.setdefault(f"retrieval/{row['corpus']}__{row['method']}__bge-base",
                           []).append(row)
    for name, rows in by_file.items():
        common.write_rows("same_subject", name, rows)
    with pytest.raises(SystemExit, match="no finished corpus"):
        summary.main([])
    assert not list((tmp_path / "summary").glob("*.csv"))


def test_summary_leaves_the_vectors_table_that_another_command_writes(tmp_path, monkeypatch):
    # vectors.py writes next_same_subject__vectors.csv from its own raw file. A summary
    # run replaces the summary's tables and must not take that one with them.
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    common.write_table("same_subject", "vectors", [{"corpus": "vault-S", **V1}])
    common.write_table("same_subject", "stale", [{"m": 1, **V1}])
    rows = retrieval()
    raw = {"retrieval": rows, "vaults": [{**rows[0], "label": "vault-mention-text-T"}]}
    monkeypatch.setattr(summary, "load", lambda: raw)
    monkeypatch.setattr(summary, "finished", lambda found: (found["retrieval"], []))
    monkeypatch.setattr(summary, "build_tables",
                        lambda found: {"decision": [{"questions": "all", **V1}]})
    summary.main([])
    assert sorted(p.name for p in (tmp_path / "summary").iterdir()) == [
        "next_same_subject__decision.csv", "next_same_subject__vectors.csv"]
    assert "vault-S" in (tmp_path / "summary" / "next_same_subject__vectors.csv").read_text()

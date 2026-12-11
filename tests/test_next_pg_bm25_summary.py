"""The summary tables of the pg_bm25 follow-up from literal ranking rows."""

import pytest

from lrr import stats
from lrr.next import common
from lrr.next.pg_bm25 import summary, tables_quality

V1 = {"code": "aaaa111111", "commit": "abc1234"}
V2 = {"code": "bbbb222222", "commit": "def5678"}
HYPHEN = {"Q1", "Q3"}


def row(store, variant, qid, recall, mrr, chunks, part="lexical"):
    answerable = qid != "Q5"
    return {**V1, "size": "S", "part": part, "store": store, "variant": variant, "id": qid,
            "type": "factoid", "subtype": "office", "hyphen_number": qid in HYPHEN,
            "answerable": answerable, "chunks": chunks, "notes": [f"N{c}" for c in chunks],
            "recall@5": recall if answerable else None, "recall@10": recall if answerable
            else None, "complete@5": recall if answerable else None,
            "mrr": mrr if answerable else None}


def ranking_rows():
    ids = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    fts5 = [(1, 1.0, [1, 2, 3]), (1, 0.5, [4, 5]), (0, 0.0, [6]), (1, 1.0, [7, 8]),
            (None, None, [9])]
    textsearch = [(1, 1.0, [1, 2, 3]), (1, 1.0, [5, 4]), (1, 1.0, [6, 1]), (1, 1.0, [7, 8]),
                  (None, None, [9])]
    rows = [row("sqlite-fts5", "bm25", q, r, m, c) for q, (r, m, c) in zip(ids, fts5)]
    rows += [row("pg_textsearch", "question", q, r, m, c)
             for q, (r, m, c) in zip(ids, textsearch)]
    rows += [row(s, v, q, 1, 1.0, [1], part="hybrid") for q in ids
             for s, v in (("study-hybrid", "terms"), ("paradedb-hybrid", "question"))]
    return rows


def test_quality_rows_by_group():
    table = tables_quality.quality_rows(ranking_rows())
    cell = {(r["store"], r["group"]): r for r in table}
    fts5 = cell[("sqlite-fts5", "all")]
    assert (fts5["n"], fts5["recall@5"], fts5["mrr"]) == (4, 0.75, 0.625)
    assert (fts5["recall@5_low"], fts5["recall@5_high"]) == pytest.approx(stats.wilson(3, 4))
    assert fts5["recall@5_interval"] == "wilson"
    assert (cell[("sqlite-fts5", "hyphen_number")]["n"],
            cell[("sqlite-fts5", "hyphen_number")]["recall@5"]) == (2, 0.5)
    assert cell[("sqlite-fts5", "other")]["recall@5"] == 1.0
    assert cell[("sqlite-fts5", "type:factoid")]["n"] == 4


def test_pairs_and_decisions():
    pairs = tables_quality.pair_rows(ranking_rows())
    h1 = {(p["group"], p["metric"]): p for p in pairs
          if p["a"] == "pg_textsearch/question" and p["b"] == "sqlite-fts5/bm25"}
    top = h1[("all", "recall@5")]
    assert top["role"] == "H1"
    assert (top["n"], top["mean_a"], top["mean_b"], top["diff"]) == (4, 1.0, 0.75, 0.25)
    assert (top["differing"], top["ahead"], top["behind"]) == (1, 1, 0)
    assert top["decision_level"] == 0.975
    assert top["decision"] is False
    assert h1[("hyphen_number", "recall@5")]["diff"] == 0.5
    assert h1[("other", "recall@5")]["diff"] == 0.0
    assert h1[("all", "mrr")]["diff"] == pytest.approx(0.375)
    h3 = next(p for p in pairs if p["a"] == "paradedb-hybrid/question"
              and p["group"] == "all" and p["metric"] == "recall@5")
    assert (h3["role"], h3["diff"], h3["decision"], h3["reading"]) == ("H3", 0.0, True, "level")
    decisions = {(d["hypothesis"], d["subject"]): d for d in tables_quality.decision_rows(
        pairs, tables_quality.agreement_rows(ranking_rows()))}
    assert decisions[("H1", "pg_textsearch")]["decision_S"] is False
    assert decisions[("H1", "pg_textsearch")]["holds"] is False
    assert decisions[("H3", "paradedb")]["decision_S"] is True
    # holding at S alone is not holding at every size
    assert decisions[("H3", "paradedb")]["holds"] is False


def test_agreement_with_fts5():
    table = tables_quality.agreement_rows(ranking_rows())
    found = next(r for r in table if r["store"] == "pg_textsearch")
    assert found["reference"] == "sqlite-fts5/bm25"
    assert found["questions"] == 5
    assert found["top10_overlap"] == pytest.approx(0.18)
    assert found["identical_top10"] == pytest.approx(0.6)
    hybrid = next(r for r in table if r["store"] == "paradedb-hybrid")
    assert hybrid["reference"] == "study-hybrid/terms"
    assert hybrid["top10_overlap"] == pytest.approx(0.1)


def test_files_of_two_code_versions_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    rows = ranking_rows()
    common.write_rows("pg_bm25", "rankings__lexical__S", rows)
    common.write_rows("pg_bm25", "rankings__lexical__L",
                      [{**r, **V2, "size": "L"} for r in rows])
    with pytest.raises(ValueError, match="more than one code"):
        summary.main()
    assert list((tmp_path / "summary").glob("*.csv")) == []


def test_files_over_different_question_sets_are_refused(tmp_path, monkeypatch):
    # A run with --limit 12 must not be paired with a full run of 180 questions.
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    rows = ranking_rows()
    common.write_rows("pg_bm25", "rankings__lexical__S", [{**r, "questions": 180} for r in rows])
    common.write_rows("pg_bm25", "rankings__hybrid__S", [{**r, "questions": 12} for r in rows])
    with pytest.raises(ValueError, match="12, 180"):
        summary.main()
    assert list((tmp_path / "summary").glob("*.csv")) == []

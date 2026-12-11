"""The answer tables from hand-made rows: build cost per answer, Holm over all six
contrasts, the per-kind rows beside the list-everything reference, which row of a cell
counts, the sensitivity and division tables, and the refusals of `summary.main`."""

import pytest
from next_global_q_toy import V1, question, summary_rows

from lrr.next import common
from lrr.next.global_q import communities, questions, summary

V2 = {"code": "bbbb222222", "commit": "def5678"}
COMMUNITY = "gq_community_c1_t600"


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "toy")
    return tmp_path


def row(arm: str, repeat: int, q: dict, primary: float, **extra) -> dict:
    return {"arm": arm, "repeat": repeat, "id": q["id"], "family": q["family"],
            "scope": q["scope"], "kind": q["kind"], "primary": primary, "usd": 0.01,
            "sweep": {"exact": 0.0, "0.5": primary, "0.6": primary, "0.8": primary},
            **V1, **extra}


# Three corpus-wide questions in two families and one division question.
QS = [question("GC01", "q1", ["1"], family="a"),
      question("GC07", "q7", ["x"], kind="list", family="b") | {"all_vocab_f1": 0.4},
      question("GT01", "qt", ["x"], kind="theme", family="b") | {"all_vocab_f1": 0.5},
      question("GD01", "qd", ["3"], family="gd01", scope="division")]
SCORES = {"GC01": 1.0, "GC07": 1.0, "GT01": 0.5, "GD01": 0.0}


def all_rows(arm: str, repeats: int) -> list[dict]:
    return [row(arm, r, q, SCORES[q["id"]]) for q in QS for r in range(repeats)]


def test_the_build_is_spread_over_every_answer_it_served(raw):
    # Three summary sets of three communities at 0.08 USD each: 0.72 USD of build, which
    # served 4 questions times 3 repeats = 12 answers, so 0.06 USD per answer.
    for set_no in range(3):
        common.write_rows("global_q", f"summaries__vault-S__C1__t600__s{set_no}",
                          summary_rows("C1", 600, set_no, ["a", "b", "c"], usd=0.08))
    rows = all_rows(COMMUNITY, 3) + all_rows(COMMUNITY + "_rc8k", 3)
    table = summary.answers_table("vault-S", rows, QS, 3)
    community = [r for r in table if r["arm"] == COMMUNITY]
    assert [r["usd_build_per_q"] for r in community] == [pytest.approx(0.06)] * len(community)
    reread = [r for r in table if r["arm"] == COMMUNITY + "_rc8k"]
    assert [r["usd_build_per_q"] for r in reread] == [0.0] * len(reread)


def test_each_arm_has_per_kind_rows_and_a_like_for_like_list_and_theme_row(raw):
    table = summary.answers_table("vault-S", all_rows("gq_rag_ref", 1), QS, 1)
    by = {(r["arm"], r["scope"], r["kind"]): r for r in table}
    assert by[("gq_rag_ref", "corpus", "all")]["primary"] == pytest.approx(2.5 / 3)
    assert by[("gq_rag_ref", "corpus", "number")]["primary"] == 1.0
    assert by[("gq_rag_ref", "corpus", "list")]["primary"] == 1.0
    assert by[("gq_rag_ref", "corpus", "theme")]["primary"] == 0.5
    assert (by[("gq_rag_ref", "corpus", "list_theme")]["primary"],
            by[("gq_rag_ref", "corpus", "list_theme")]["n"]) == (0.75, 2)
    assert by[("gq_rag_ref", "division", "all")]["primary"] == 0.0
    reference = by[("vocab_all", "corpus", "list_theme")]
    assert (reference["primary"], reference["n"]) == (pytest.approx(0.45), 2)


def test_holm_adjusts_over_all_six_contrasts_with_a_missing_p_counted_as_one():
    rows = [{"complete": True, "p": 0.01}, {"complete": True, "p": 0.02}] + [
        {"complete": False}] * 4
    out = summary.holm_column(rows)
    assert [r.get("p_holm") for r in out] == [pytest.approx(0.06), pytest.approx(0.10),
                                              None, None, None, None]
    assert "p_holm" not in rows[0]  # the rows given are not changed


def test_a_scored_row_wins_over_an_error_row_of_the_same_cell():
    q = QS[0]
    scored = row("gq_rag_ref", 0, q, 1.0)
    failed = row("gq_rag_ref", 0, q, 0.0, error="RateLimitError: slow down")
    later = row("gq_rag_ref", 0, q, 0.5)
    assert summary.cells([scored, failed])[("gq_rag_ref", 0, "GC01")]["primary"] == 1.0
    assert summary.cells([failed, scored])[("gq_rag_ref", 0, "GC01")]["primary"] == 1.0
    assert summary.cells([scored, later])[("gq_rag_ref", 0, "GC01")]["primary"] == 0.5
    assert summary.cells([failed])[("gq_rag_ref", 0, "GC01")]["error"]


def test_the_sensitivity_table_labels_each_arm_by_match_target_level_and_reduce():
    rows = [row(COMMUNITY, 0, QS[0], 1.0), row(COMMUNITY, 0, QS[1], 0.5),
            row(COMMUNITY + "_rc8k", 0, QS[0], 0.0), row(COMMUNITY + "_rc8k", 0, QS[1], 0.0)]
    out = summary.sensitivity_table("vault-S", rows, QS)
    got = [(r["arm"], r["kind"], r["setting"], r["primary"], r["n"]) for r in out]
    assert got == [
        (COMMUNITY, "match", "exact", 0.0, 2), (COMMUNITY, "match", "0.5", 0.75, 2),
        (COMMUNITY, "match", "0.6", 0.75, 2), (COMMUNITY, "match", "0.8", 0.75, 2),
        (COMMUNITY, "reduce", "90000", 0.75, 2), (COMMUNITY, "target", "600", 0.75, 2),
        (COMMUNITY, "level", "C1", 0.75, 2),
        (COMMUNITY + "_rc8k", "match", "exact", 0.0, 2),
        (COMMUNITY + "_rc8k", "match", "0.5", 0.0, 2),
        (COMMUNITY + "_rc8k", "match", "0.6", 0.0, 2),
        (COMMUNITY + "_rc8k", "match", "0.8", 0.0, 2),
        (COMMUNITY + "_rc8k", "reduce", "8000", 0.0, 2),
        (COMMUNITY + "_rc8k", "target", "600", 0.0, 2),
        (COMMUNITY + "_rc8k", "level", "C1", 0.0, 2)]


def test_the_division_table_averages_the_division_questions_only():
    division = [question("GD01", "a", ["1"], family="gd01", scope="division"),
                question("GD02", "b", ["2"], family="gd02", scope="division")]
    rows = [row("gq_rag_ref", 0, division[0], 1.0), row("gq_rag_ref", 0, division[1], 0.0),
            row("gq_rag_ref", 0, QS[0], 1.0)]
    out = summary.division_table("vault-L", rows, division + QS[:1], 1)
    assert [(r["arm"], r["n"], r["primary"]) for r in out] == [("gq_rag_ref", 2, 0.5)]


def write_answers(qs: list[dict], sha: str, stamp: dict) -> None:
    rows = [row("gq_rag_ref", 0, q, 1.0) | {"questions_sha": sha} | stamp for q in qs]
    common.write_rows("global_q", "answers__vault-S__gq_rag_ref__r0", rows)


def test_the_summary_refuses_answers_scored_against_another_question_set(raw):
    common.write_rows("global_q", "questions__vault-S", [q | V1 for q in QS])
    write_answers(QS, "0" * 64, V1)
    with pytest.raises(ValueError, match="another question set"):
        summary.main()


def test_the_summary_refuses_summaries_or_grades_of_another_code_version(raw):
    common.write_rows("global_q", "questions__vault-S", [q | V1 for q in QS])
    write_answers(QS, questions.questions_sha(questions.load("vault-S")), V1)
    summary.main()  # one code version: the tables are written
    assert common.table_path("global_q", "answers").exists()
    common.write_rows("global_q", "summaries__vault-S__C1__t600__s0",
                      [r | V2 for r in summary_rows("C1", 600, 0, ["a", "b", "c"])])
    with pytest.raises(ValueError, match="more than one code version"):
        summary.main()
    common.write_rows("global_q", "summaries__vault-S__C1__t600__s0",
                      summary_rows("C1", 600, 0, ["a", "b", "c"]))
    common.write_rows("global_q", "judge__vault-S__gq_rag_ref__r0__gpt-5.4-nano",
                      [{"id": "GT01", "scores": {"answer_accuracy": 1.0}, **V2}])
    with pytest.raises(ValueError, match="more than one code version"):
        summary.main()

"""Gold structured queries: hand-written SQL per question template, run through the
read-only `run_query`, whose answers must reproduce the reference answers exactly."""

import pytest

from lrr.arms.text2sql import build_db, run_query
from lrr.corpus import load_questions
from lrr.metrics import score_answer
from lrr.next.router import gold


def test_quote_doubles_single_quotes():
    assert gold.quote("O'Neil") == "'O''Neil'"
    assert gold.quote("Alpha") == "'Alpha'"


def test_a_list_answer_joins_the_first_cells(bench):
    db = build_db(bench.index.vault)
    _, rows = run_query(db, "SELECT title FROM project WHERE lead = " + gold.quote("Delta")
                        + " ORDER BY title")
    assert gold.answer_text(rows, "list") == "Alpha, Beta"
    assert score_answer("Alpha, Beta", ["Alpha", "Beta"], "list")["em"] == 1.0


def test_answer_text_for_no_rows_and_a_number():
    assert gold.answer_text([], "entity") == "NOT_FOUND"
    assert gold.answer_text([(2,)], "number") == "2"


def test_a_chain_walks_frontmatter_columns(bench):
    db = build_db(bench.index.vault)
    kinds = gold.table_of_titles(db)
    assert kinds == {"Alpha": "project", "Beta": "project", "Gamma": "incident",
                     "Delta": "person"}
    assert gold.chain_answer(db, kinds, ["Alpha", "lead", "Delta"], "lead") == "Delta"
    assert gold.chain_answer(db, kinds, ["Alpha", "status", "active"], "status") == "active"
    assert gold.chain_answer(db, kinds, ["Nobody", "lead", "x"], "lead") is None


def test_the_question_patterns_pick_out_the_names():
    pattern, _ = gold.CROSSNOTE["joined_first"]
    match = pattern.search("Who joined first: Keiko Zamora, Vito Weller or Farid Silvestri?")
    assert match is not None
    assert match.groups() == ("Keiko Zamora", "Vito Weller", "Farid Silvestri")
    pattern, _ = gold.CROSSNOTE["earlier_project"]
    match = pattern.search("Which project started earlier, Project Preigei or Project Vluho?")
    assert match is not None
    assert match.groups() == ("Project Preigei", "Project Vluho")


@pytest.fixture(scope="module")
def vault_s():
    rows = gold.gold_rows("S", load_questions("vault-S"))
    db, kinds, _ = gold.database("S")
    return rows, db, kinds


def test_on_vault_s_every_gold_query_reproduces_the_reference(vault_s):
    rows, _, _ = vault_s
    assert len(rows) == 51
    assert all(row["em"] == 1.0 for row in rows)
    assert sum(row["sql_friendly"] for row in rows) == 43
    answers = {row["id"]: row["answer"] for row in rows}
    assert [answers[i] for i in ("X009", "X010", "X011", "X012")] == ["3", "4", "2", "4"]
    assert "F001" not in answers
    assert {row["template"] for row in rows if row["id"].startswith("X")} == {
        "projects_of_team", "incidents_on_component", "incident_count_for_team",
        "earlier_project", "joined_first", "latest_decision", "members_at_office",
        "attended_both"}
    assert next(r for r in rows if r["id"] == "X009")["evidence_groups"] == 6


def test_sql_outcome_on_vault_s(vault_s):
    _, db, kinds = vault_s
    questions = {q["id"]: q for q in load_questions("vault-S")}
    outcomes = {i: gold.sql_outcome(db, questions[i], gold.gold_for(db, kinds, questions[i]))
                for i in ("U016", "X013", "F001")}
    assert outcomes == {"U016": "no_rows", "X013": "gold_answers", "F001": "unknown"}

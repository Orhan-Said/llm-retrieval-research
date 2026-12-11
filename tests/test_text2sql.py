import asyncio
import sqlite3

import pytest
from toy import FakeAsk

from lrr.arms import text2sql


@pytest.fixture
def db(bench):
    return text2sql.build_db(bench.index.vault)


def test_each_note_type_becomes_a_table_with_links_unwrapped(db):
    rows = db.execute("SELECT title, lead, status, budget FROM project ORDER BY title").fetchall()
    assert rows == [("Alpha", "Delta", "active", 120), ("Beta", "Delta", "paused", 80)]
    assert db.execute("SELECT title, severity, date FROM incident").fetchall() == [
        ("Gamma", "SEV1", "2024-03-01")]


def test_links_and_tags_are_tables(db):
    links = db.execute("SELECT source, target FROM links ORDER BY source, target").fetchall()
    assert links == [("Alpha", "Delta"), ("Alpha", "Gamma"), ("Beta", "Delta"),
                     ("Delta", "Alpha")]
    assert db.execute("SELECT tag FROM tags WHERE title = 'Alpha' ORDER BY tag").fetchall() == [
        ("project",), ("q3",)]


def test_the_schema_shown_to_the_model_names_columns_and_gives_sample_rows(db):
    shown = text2sql.schema(db)
    assert 'CREATE TABLE "project" ("title", "lead", "status", "budget");' in shown
    assert "-- e.g. ('Alpha', 'Delta', 'active', 120)" in shown


def test_a_select_runs_and_reports_its_columns(db):
    columns, rows = text2sql.run_query(db, "SELECT title, budget FROM project WHERE budget > 100")
    assert (columns, rows) == (["title", "budget"], [("Alpha", 120)])


@pytest.mark.parametrize("statement", [
    "DROP TABLE project",
    "DELETE FROM project",
    "INSERT INTO project (title) VALUES ('x')",
    "UPDATE project SET status = 'gone'",
    "CREATE TABLE evil (x)",
    "ATTACH DATABASE ':memory:' AS other",
    "PRAGMA table_info(project)",
])
def test_anything_but_reading_is_refused(db, statement):
    with pytest.raises(sqlite3.DatabaseError):
        text2sql.run_query(db, statement)
    assert db.execute("SELECT count(*) FROM project").fetchone() == (2,)


def test_a_query_that_never_ends_is_aborted(db):
    endless = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT max(x) FROM c"
    with pytest.raises(sqlite3.OperationalError, match="interrupted"):
        text2sql.run_query(db, endless)
    assert text2sql.run_query(db, "SELECT count(*) FROM links")[1] == [(4,)]


def run(bench, monkeypatch, *replies):
    fake = FakeAsk(*replies)
    monkeypatch.setattr(text2sql, "ask", fake)
    arm = text2sql.make_text2sql(bench.index.vault)
    return asyncio.run(arm(bench, {"question": "Which project is active?"})), fake


def test_the_arm_answers_from_the_rows_its_query_returned(bench, monkeypatch):
    outcome, fake = run(bench, monkeypatch,
                        "```sql\nSELECT title FROM project WHERE status = 'active';\n```",
                        "ANSWER: Alpha")
    assert [purpose for _, purpose in fake.seen] == ["sql", "answer"]
    assert outcome.trace == {"sql": "SELECT title FROM project WHERE status = 'active'", "rows": 1,
                             "result_chars": len("title\nAlpha"), "query_failed": False}
    assert outcome.contexts[0].endswith("Result (1 rows):\ntitle\nAlpha")
    assert outcome.docs == ["Alpha"]
    assert outcome.reply == "ANSWER: Alpha"


def test_the_arm_abstains_when_the_model_says_the_database_cannot_answer(bench, monkeypatch):
    outcome, fake = run(bench, monkeypatch, "NO_QUERY")
    assert outcome.reply.endswith("ANSWER: NOT_FOUND")
    assert len(fake.seen) == 1
    assert outcome.trace == {"sql": None, "attempts": 1, "query_failed": False}


def test_a_rejected_statement_is_sent_back_once_with_the_error(bench, monkeypatch):
    outcome, fake = run(bench, monkeypatch, "```sql\nSELECT nope FROM project\n```",
                        "```sql\nSELECT title FROM project WHERE budget < 100\n```",
                        "ANSWER: Beta")
    assert [purpose for _, purpose in fake.seen] == ["sql", "sql", "answer"]
    retry = fake.seen[1][0][-1][1]
    assert "no such column: nope" in retry
    assert outcome.docs == ["Beta"]
    assert len(outcome.calls) == 3


def test_two_rejected_statements_end_in_an_abstention_not_a_crash(bench, monkeypatch):
    outcome, fake = run(bench, monkeypatch, "```sql\nDROP TABLE project\n```")
    assert len(fake.seen) == 2
    assert outcome.reply.endswith("ANSWER: NOT_FOUND")
    assert "not authorized" in outcome.trace["error"]


def test_a_failed_query_is_marked_as_failed_and_a_declined_one_is_not(bench, monkeypatch):
    failed, _ = run(bench, monkeypatch, "```sql\nDROP TABLE project\n```")
    assert failed.trace["query_failed"] is True
    assert failed.trace["attempts"] == 2
    declined, _ = run(bench, monkeypatch, "NO_QUERY")
    assert declined.trace == {"sql": None, "attempts": 1, "query_failed": False}
    answered, _ = run(bench, monkeypatch, "```sql\nSELECT title FROM project\n```", "ANSWER: x")
    assert answered.trace["query_failed"] is False


def test_a_huge_result_is_cut_before_it_reaches_the_prompt_and_the_context_says_so(
        bench, monkeypatch):
    outcome, fake = run(bench, monkeypatch,
                        "```sql\nSELECT printf('%.*c', 20000, 'x') AS x\n```", "ANSWER: NOT_FOUND")
    context = outcome.contexts[0]
    head, table = context.split("):\n", 1)
    # "x" header line plus 20000 x's is 20002 characters; the first 8000 are kept
    assert head.endswith("Result (1 rows, cut to the first 8000 of 20002 characters")
    assert table == "x\n" + "x" * 7998
    assert text2sql.MAX_RESULT_CHARS == 8000
    assert fake.seen[1][0][1][1] == f"{context}\n\nQuestion: Which project is active?"
    assert outcome.trace["result_chars"] == 20002


def test_titles_count_as_found_only_from_rows_the_model_was_shown(bench, monkeypatch):
    monkeypatch.setattr(text2sql, "MAX_RESULT_CHARS", len("title\nAlpha\nBe"))
    outcome, _ = run(bench, monkeypatch,
                     "```sql\nSELECT title FROM project ORDER BY title\n```", "ANSWER: Alpha")
    assert outcome.contexts[0].endswith("Result (2 rows, cut to the first 14 of 16 characters):"
                                        "\ntitle\nAlpha\nBe")
    assert outcome.docs == ["Alpha"]  # Beta's row was cut, so the model never saw it


def test_a_cell_that_spans_lines_does_not_make_cut_rows_count_as_shown():
    rows = [("line1\nline2\nline3\nline4",), ("Alpha",), ("Beta",)]
    lines = text2sql.render_lines(["title"], rows)
    table = text2sql.render(["title"], rows)
    assert table == "title\nline1\nline2\nline3\nline4\nAlpha\nBeta"
    # 30 characters keep the header and the first row with its newline, nothing of
    # Alpha; counting newlines would have called four rows whole
    assert text2sql.cut(table, lines, 30) == ("title\nline1\nline2\nline3\nline4\n", 1)
    assert text2sql.cut(table, lines, 35) == ("title\nline1\nline2\nline3\nline4\nAlpha", 1)
    assert text2sql.cut(table, lines, 36) == ("title\nline1\nline2\nline3\nline4\nAlpha\n", 2)
    assert text2sql.cut(table, lines, len(table)) == (table, 3)


def test_a_title_after_a_multi_line_value_that_was_cut_is_not_found(bench, monkeypatch):
    monkeypatch.setattr(text2sql, "MAX_RESULT_CHARS", len("title\na\nb\nc\nB"))
    outcome, _ = run(bench, monkeypatch,
                     "```sql\nSELECT 'a' || char(10) || 'b' || char(10) || 'c' AS title "
                     "UNION ALL SELECT 'Beta'\n```", "ANSWER: NOT_FOUND")
    assert outcome.contexts[0].endswith("Result (2 rows, cut to the first 13 of 16 characters):"
                                        "\ntitle\na\nb\nc\nB")
    assert outcome.docs == []  # only "B" of Beta's row reached the model


@pytest.mark.parametrize("statement", [
    "SELECT zeroblob(5000000)",
    "SELECT printf('%.*c', 2000000, 'x')",
    "SELECT randomblob(2000000)",
])
def test_one_value_cannot_grow_past_the_length_limit(db, statement):
    with pytest.raises(sqlite3.DataError, match="too big"):
        text2sql.run_query(db, statement)

"""Gold structured queries: what a perfect query writer would send to the database.

No gold SQL exists in the repository, so the structured path's best case is written
here by hand, one statement per question template, with the names from the question
inlined as SQLite string literals (`run_query` takes no parameters) and run through
`run_query` with its read-only guard. Chain questions whose every hop is a
frontmatter column (`SQL_FIELDS`) are answered by walking the columns. A gold answer
is only trusted where it reproduces the reference answer (`score_answer`, em 1.0).
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass

from lrr.arms.text2sql import build_db, run_query
from lrr.corpus import ROOT
from lrr.metrics import score_answer
from lrr.vault.chains import SQL_FIELDS
from lrr.vault.parse import load_vault

NOT_FOUND = "NOT_FOUND"
# Tables that hold no note: the link graph and the tags.
NOT_NOTES = frozenset({"links", "tags"})

CROSSNOTE: dict[str, tuple[re.Pattern[str], str]] = {
    "projects_of_team": (re.compile(r"Which projects is (.+) responsible for\?"),
                         "SELECT title FROM project WHERE team = {0} ORDER BY title"),
    "incidents_on_component": (re.compile(r"Which incidents affected (.+)\?"),
                               "SELECT title FROM incident WHERE component = {0} "
                               "ORDER BY title"),
    "incident_count_for_team": (re.compile(r"owned by (.+)\?"),
                                "SELECT count(*) FROM incident i JOIN component c "
                                "ON i.component = c.title WHERE c.owner_team = {0}"),
    "earlier_project": (re.compile(r"earlier, (.+) or (.+)\?"),
                        "SELECT title FROM project WHERE title IN ({0}, {1}) "
                        "ORDER BY start LIMIT 1"),
    "joined_first": (re.compile(r"first: (.+), (.+) or (.+)\?"),
                     "SELECT title FROM person WHERE title IN ({0}, {1}, {2}) "
                     "ORDER BY joined LIMIT 1"),
    "latest_decision": (re.compile(r"decision record for (.+)\?"),
                        "SELECT title FROM decision WHERE project = {0} "
                        "ORDER BY date DESC LIMIT 1"),
}
# Two cross-note subtypes the published label marks False, although a query over the
# link table answers them: office and attendance live in links, not in columns.
LINKS: dict[str, tuple[re.Pattern[str], str]] = {
    "members_at_office": (re.compile(r"members of (.+) are based at the (.+)\?"),
                          "SELECT count(*) FROM person p JOIN links l ON l.source = p.title "
                          "AND l.target = {1} WHERE p.team = {0}"),
    "attended_both": (re.compile(r"both the (.+) meeting and the (.+) meeting"),
                      "SELECT l1.target FROM links l1 JOIN links l2 ON l1.target = l2.target "
                      "JOIN person p ON p.title = l1.target WHERE l1.source = {0} "
                      "AND l2.source = {1} ORDER BY l1.target"),
}
TEMPLATES = {**CROSSNOTE, **LINKS}
GHOST = re.compile(r"Who leads (.+)\?")
CHAIN_TYPES = ("factoid", "multi-hop")


@dataclass(frozen=True)
class Gold:
    id: str
    template: str
    sql: str
    rows: int
    answer: str
    em: float
    f1: float
    seconds: float


def quote(value: str) -> str:
    """A SQLite string literal for a name taken from a question."""
    return "'" + value.replace("'", "''") + "'"


def table_of_titles(db: sqlite3.Connection) -> dict[str, str]:
    """Each note title and the table (note type) it is a row of."""
    names = [name for (name,) in db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
             if name not in NOT_NOTES]
    return {title: name for name in names
            for (title,) in db.execute(f'SELECT title FROM "{name}"')}


def chain_answer(db: sqlite3.Connection, kinds: dict[str, str], path: list[str],
                 subtype: str) -> str | None:
    """Follow the predicates of `subtype` from `path[0]`, one column per hop; None
    when a hop finds no row or no value."""
    current: object = path[0]
    for predicate in subtype.split("/"):
        table = kinds.get(str(current))
        if table is None:
            return None
        _, rows = run_query(db, f'SELECT "{predicate}" FROM "{table}" '
                                f"WHERE title = {quote(str(current))}")
        if not rows or rows[0][0] is None:
            return None
        current = rows[0][0]
    return str(current)


def answer_text(rows: list[tuple], kind: str) -> str:
    """The answer line a reader of the result would write."""
    if not rows:
        return NOT_FOUND
    if kind == "list":
        return ", ".join(str(row[0]) for row in rows)
    return str(rows[0][0])


def chain_is_structured(kinds: dict[str, str], q: dict) -> bool:
    """Whether every hop of a chain question is a frontmatter column."""
    current: object = q["path"][0]
    values = q["path"][2:]
    for predicate, value in zip(q["subtype"].split("/"), values, strict=True):
        if (kinds.get(str(current)), predicate) not in SQL_FIELDS:
            return False
        current = value
    return True


def template_of(kinds: dict[str, str], q: dict) -> str | None:
    """The gold template that applies to a question, or None."""
    if q["type"] == "cross-note":
        return q["subtype"] if q["subtype"] in TEMPLATES else None
    if q["type"] in CHAIN_TYPES and q.get("path") and chain_is_structured(kinds, q):
        return "chain"
    return None


def statement(template: str, q: dict) -> str:
    pattern, sql = TEMPLATES[template]
    match = pattern.search(q["question"])
    if match is None:
        raise ValueError(f"{q['id']}: the {template} pattern does not match {q['question']!r}")
    return sql.format(*(quote(group) for group in match.groups()))


def gold_answer(db: sqlite3.Connection, kinds: dict[str, str], q: dict,
                template: str) -> tuple[str, str, int]:
    """The statement, the answer and the number of result rows of one question."""
    if template == "chain":
        answer = chain_answer(db, kinds, q["path"], q["subtype"])
        hops = len(q["subtype"].split("/"))
        return f"chain of {hops} column lookups", answer or NOT_FOUND, int(answer is not None)
    sql = statement(template, q)
    _, rows = run_query(db, sql)
    return sql, answer_text(rows, q["answer_kind"]), len(rows)


def gold_for(db: sqlite3.Connection, kinds: dict[str, str], q: dict) -> Gold | None:
    """The gold query's answer and its score; None when no template applies."""
    template = template_of(kinds, q)
    if template is None:
        return None
    start = time.perf_counter()
    sql, answer, rows = gold_answer(db, kinds, q, template)
    seconds = time.perf_counter() - start
    scores = score_answer(answer, q["answer"], q["answer_kind"])
    return Gold(q["id"], template, sql, rows, answer, scores["em"], scores["f1"], seconds)


def ghost_missing(db: sqlite3.Connection, q: dict) -> bool:
    """A question about a project that is not a row of `project`."""
    match = GHOST.fullmatch(q["question"])
    if q["subtype"] != "no_such_entity" or match is None:
        return False
    _, rows = run_query(db, f"SELECT count(*) FROM project WHERE title = {quote(match[1])}")
    return rows[0][0] == 0


def sql_outcome(db: sqlite3.Connection, q: dict, gold: Gold | None) -> str:
    """What the structured path would do with a question sent to it that the target
    does not list: answer it exactly, return nothing (so the trace rule falls back),
    or something not known without a model."""
    if gold is not None and gold.em == 1.0:
        return "gold_answers"
    if ghost_missing(db, q):
        return "no_rows"
    return "unknown"


def database(size: str) -> tuple[sqlite3.Connection, dict[str, str], float]:
    """The database `build_db` makes of one vault size, its titles, and the build time."""
    vault = load_vault(ROOT / "data" / "vault" / size)
    start = time.perf_counter()
    db = build_db(vault)
    built = time.perf_counter() - start
    return db, table_of_titles(db), built


def gold_rows(size: str, questions: list[dict]) -> list[dict]:
    """One row per question a gold template answers, on one vault size."""
    db, kinds, built = database(size)
    rows = []
    for q in questions:
        found = gold_for(db, kinds, q)
        if found is None:
            continue
        rows.append({"size": size, "id": q["id"], "type": q["type"], "subtype": q["subtype"],
                     "sql_friendly": q["sql_friendly"], "template": found.template,
                     "sql": found.sql, "rows": found.rows, "answer": found.answer,
                     "em": found.em, "f1": found.f1, "seconds": round(found.seconds, 6),
                     "evidence_groups": len(q["evidence"]), "build_s": round(built, 4)})
    return rows

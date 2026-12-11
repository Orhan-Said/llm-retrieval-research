"""Every prompt the generator sees. On one corpus the answer rules are the same in
every arm, so arms differ only in what context they put in front of the model.
The wording follows the corpus (Source): the vault's prompts describe an
organisation's notes and ask for normalised formats; the public set's describe
Wikipedia passages and ask for the answer as the passages write it."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """What a corpus is, in the words its prompts use, and the answer formats its
    gold answers are stored in. The vault's gold answers are normalised (ISO dates,
    bare digits), so its rules ask for those; MuSiQue's are spans as the passage
    writes them, so its rules ask for the span unchanged (lrr.metrics.span_scores)."""

    about: str  # what the questions are about
    item: str  # one document, as the prompt names it
    links: str  # how links are written, if the documents have any
    formats: str  # answer-format rules when documents are shown
    formats_unseen: str  # the same when nothing is shown (closed book)
    agent_about: str  # the agent's opening sentence, which says what it cannot see
    hyde_source: str  # where an invented passage could appear

    @property
    def items(self) -> str:
        return f"{self.item}s"


VAULT_FORMATS = """\
- A person, team, project, note or other named thing: its name exactly as written.
- A date: YYYY-MM-DD.
- A number or an amount: digits only, no units, no thousands separators.
- Several items: separate them with "; "."""

VAULT = Source(
    about="an organisation's internal notes", item="note",
    links=' [[Name]] is a link to the note with that title; [[Name|label]] shows "label" '
          'but points to "Name".',
    formats=VAULT_FORMATS, formats_unseen=VAULT_FORMATS,
    agent_about="an organisation's internal notes, a vault of linked Markdown files. You "
                "cannot see the notes",
    hyde_source="an organisation's internal notes")

WIKIPEDIA = Source(
    about="passages from Wikipedia", item="passage", links="",
    formats="- The shortest phrase that answers the question, written exactly as the "
            "passages write it.\n"
            "- Do not reformat dates or numbers: copy them as the passages write them.",
    formats_unseen="- The shortest phrase that answers the question.\n"
                   "- Write a date or a number the way running text writes it; do not "
                   "reformat it (no YYYY-MM-DD).",
    agent_about="passages from Wikipedia. The tools call each passage a note. You cannot "
                "see the passages",
    hyde_source="a Wikipedia article")

PUBLIC = {"musique": WIKIPEDIA}


def source_for(corpus: str, is_vault: bool) -> Source:
    """The vault's prompts for any vault (it has links and frontmatter), the public
    set's by name. An unknown public corpus raises rather than borrowing the vault's
    framing, which is what the public set once got by default."""
    if is_vault:
        return VAULT
    if corpus not in PUBLIC:
        raise ValueError(f"no prompts for corpus {corpus!r}; known: {', '.join(PUBLIC)}")
    return PUBLIC[corpus]


ANSWER_LINE_RULES = """\
Finish with one line in exactly this form:
ANSWER: <the answer and nothing else>

Rules for that line:
"""


def answer_rules(source: Source, shown: bool = True) -> str:
    """With documents shown, NOT_FOUND means they do not hold the answer; with
    none (closed book), it means the model does not know it."""
    if shown:
        return (f"{ANSWER_LINE_RULES}{source.formats}\n"
                "- If the answer is not there: NOT_FOUND. Do not guess.")
    return (f"{ANSWER_LINE_RULES}{source.formats_unseen}\n"
            "- If you do not know the answer: NOT_FOUND.")


def with_context(source: Source) -> str:
    return (f"You answer questions about {source.about}. Use only the {source.items} given "
            f"to you. They are the only source of truth, and they may not contain the "
            f"answer.{source.links}\n\n" + answer_rules(source))


# The same on every corpus: the closed-book score measures what the model knows,
# so the prompt must not frame the questions as being about private documents.
CLOSED_BOOK_INTRO = ("You answer questions. You have not been given any documents: answer "
                     "from what you know.")


def closed_book(source: Source) -> str:
    return f"{CLOSED_BOOK_INTRO}\n\n" + answer_rules(source, shown=False)


def hyde(source: Source) -> str:
    return (f"Write a short passage, three or four sentences, that could appear in "
            f"{source.hyde_source} and that would answer the question. Invent plausible "
            f"details where needed; the passage is only used to search the real "
            f"{source.items}. Reply with the passage alone.")


def multi_query(source: Source) -> str:
    return (f"Rewrite the question as three different search queries that together are "
            f"likely to find every {source.item} needed to answer it. If the question "
            f"depends on an intermediate fact, make one query ask for that fact. Reply "
            f"with the three queries, one per line, and nothing else.")


def agent(source: Source) -> str:
    link = f" [[Name]] is a link to the {source.item} with that title." if source.links else ""
    return (f"You answer questions about {source.agent_about}: use the tools to find and "
            f"read them. Several lookups are often needed, since one {source.item} may "
            f"point to another that holds the fact. Stop as soon as you can answer, or "
            f"once you are confident the {source.items} do not contain the answer.{link}"
            "\n\n" + answer_rules(source))


OUT_OF_LOOKUPS = """\
You have used all your lookups. Answer now from what you have found. If it is \
not enough, the answer is NOT_FOUND."""

# text2sql runs on the vault only.
ANSWER_RULES = answer_rules(VAULT)

SQL_WRITE = """\
You translate a question into one SQLite SELECT statement. The database was \
built from the frontmatter and the links of an organisation's notes: one table \
per note type, plus `links` (which note links to which) and `tags`. Text in the \
body of a note is not in the database.

Reply with the statement alone inside a ```sql block. If the database cannot \
answer the question, reply with the single word NO_QUERY.

{schema}"""

SQL_ANSWER = """\
You answer a question about an organisation's notes from the result of a \
database query over the notes' frontmatter and links. Use only that result.

""" + ANSWER_RULES

KG_EXTRACT = """\
Extract the facts stated in a passage from an organisation's notes as \
(subject, relation, object) triples.

- Subject and object are names exactly as written: people, teams, projects, \
components, incidents, decisions, meetings, offices, vendors, dates, amounts. \
Write a [[Name]] or [[Name|label]] link as Name.
- The relation is a short verb phrase in snake_case, for example led_by, \
based_at, depends_on, resolved_by, started_on.
- Cover every fact the passage states, one triple per fact. Replace pronouns \
and "the team" style references with the name they stand for.
- Do not add facts the passage does not state."""

ANSWER_LINE = re.compile(r"^\s*\**ANSWER\**\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


def question_block(question: str, contexts: list[str]) -> str:
    notes = "\n\n".join(f"<note {i}>\n{c}\n</note {i}>" for i, c in enumerate(contexts, 1))
    return f"{notes}\n\nQuestion: {question}"


def parse_answer(reply: str) -> str | None:
    """The text after the last `ANSWER:`; None when the model left the line out."""
    found = ANSWER_LINE.findall(reply)
    return found[-1].strip().strip("*").strip() if found else None

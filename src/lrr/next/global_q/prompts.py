"""The three prompts of the global_q arms, fixed before any run, and the parser of the
map step's scored points.

The summary prompt is generic on purpose: it names no question type, cause, count or
fact the questions ask about, so the community reports cannot have been written for
the questions. The map and reduce prompts follow the global search of the GraphRAG
paper: each analyst sees one part, scores up to five points, and the reduce step
answers from the points, highest score first. The reduce step ends with the study's
answer rules (`lrr.prompts.answer_rules(VAULT)`), so every arm answers in one format.
"""

from __future__ import annotations

import re

from lrr.next.global_q.settings import MAP_POINTS, POINT_WORDS, WORDS_PER_TOKEN
from lrr.prompts import VAULT, answer_rules

SUMMARY = """\
You write a report about one community of an organisation's internal notes: a group of \
notes that link to each other. The notes follow.

Write the report in at most {words} words:
- a title that names the community's main subjects;
- a summary paragraph;
- up to eight findings, each a one-line heading followed by two or three sentences about \
the community's key entities, how they relate, and what happened.

Use only what the notes say, and write names as the notes write them. Do not add anything \
the notes do not state."""

MAP = f"""\
You help answer a question about an organisation's internal notes. You see one part of \
the material; other analysts see the other parts, and no two parts overlap.

From this part only, list up to {MAP_POINTS} points that help answer the question. Each \
point states facts from this part, with names and numbers as the part gives them, in at \
most {POINT_WORDS} words. Rate each point from 0 (no help) to 100 (essential).

Write one point per line, in exactly this form:
score: <0-100> | <point>

If this part holds nothing that helps, write the single line:
score: 0 | nothing relevant"""

REDUCE = """\
You answer a question about an organisation's internal notes from points that analysts \
wrote, each from a different part of the material; no two parts overlap. The points are \
listed with the analyst's helpfulness score, highest first. Use only these points. Where \
several parts report on the same question, combine what they say.

""" + answer_rules(VAULT)

POINT = re.compile(r"^\s*score\s*:\s*(\d{1,3})\s*\|\s*(.+?)\s*$", re.IGNORECASE)
Point = tuple[int, str]


def words_for(target: int) -> int:
    return round(WORDS_PER_TOKEN * target)


def summary_messages(text: str, target: int) -> list:
    return [("system", SUMMARY.format(words=words_for(target))), ("human", text)]


def map_messages(question: str, batch: str) -> list:
    return [("system", MAP), ("human", f"<part>\n{batch}\n</part>\n\nQuestion: {question}")]


def point_lines(points: list[Point]) -> str:
    return "\n".join(f"score: {score} | {text}" for score, text in points)


def reduce_messages(question: str, points: list[Point]) -> list:
    return [("system", REDUCE),
            ("human", f"<points>\n{point_lines(points)}\n</points>\n\nQuestion: {question}")]


def parse_points(reply: str, limit: int = MAP_POINTS) -> tuple[list[Point], int]:
    """The scored points of a map reply, at most `limit` of them, and how many non-empty
    lines did not parse. A score above 100 does not parse."""
    points: list[Point] = []
    malformed = 0
    for line in reply.splitlines():
        if not line.strip():
            continue
        found = POINT.match(line)
        if found is None or int(found.group(1)) > 100:
            malformed += 1
        elif len(points) < limit:
            points.append((int(found.group(1)), found.group(2)))
    return points, malformed

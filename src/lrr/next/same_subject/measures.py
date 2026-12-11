"""Per-question measures of where the start and answer notes, and the notes that carry
a mention, end up in a method's ranking.

`family_of`, `lookalikes`, `pooled`, `pool_counts` and `count` are copies of
src/lrr/report/two_note.py: that folder is outside the code digest, so a change there
must not change this follow-up's tables without changing its code version.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

FAMILIES = ("opaque", "alias")
TOP = 5
SERIES = re.compile(r"^([A-Za-z]+)-\d+$")
SEEDED = ("graph_expand", "graph_expand_outlinks", "graph_ppr")  # methods that record seeds


def family_of(question: dict) -> str | None:
    """`link-following/opaque` or `link-following/alias` for a question whose evidence
    is a start note and an answer note, else None."""
    family = str(question.get("subtype") or "").split("/")[0]
    two = [len(group) for group in question.get("evidence", [])] == [1, 1]
    if question.get("type") == "link-following" and family in FAMILIES and two:
        return f"link-following/{family}"
    return None


def lookalikes(docs: list[str], answer: str) -> int:
    """Notes in the same numbered series as the answer note, not counting the answer."""
    series = SERIES.match(answer)
    if not series:
        return 0
    return sum(1 for doc in docs
               if doc != answer and (m := SERIES.match(doc)) and m.group(1) == series.group(1))


def pooled(rows: list[dict]) -> bool:
    """True when every row records the pool its reranker was offered, False when none
    does; a mix is refused."""
    has = [isinstance(row.get("trace"), dict) and "pool" in row["trace"] for row in rows]
    if any(has) and not all(has):
        first = rows[0]
        raise ValueError(f"{first['method']} on {first['corpus']}: {sum(has)} of {len(rows)} "
                         "rows record a reranker pool and the others none; rows of two "
                         "kinds were mixed")
    return all(has)


def pool_counts(rows: list[dict], questions: Mapping[str, dict], has_pool: bool) -> dict:
    if not has_pool:
        return {"start_pool": None, "answer_pool": None, "lookalikes_pool": None}
    pools = [(row["trace"]["pool"], questions[row["id"]]["evidence"]) for row in rows]
    return {"start_pool": sum(evidence[0][0] in pool for pool, evidence in pools),
            "answer_pool": sum(evidence[1][0] in pool for pool, evidence in pools),
            "lookalikes_pool": sum(lookalikes(pool, evidence[1][0])
                                   for pool, evidence in pools) / len(rows)}


def count(rows: list[dict], questions: Mapping[str, dict], has_pool: bool) -> dict:
    tops = [(row["docs"][:TOP], questions[row["id"]]["evidence"]) for row in rows]
    start = [evidence[0][0] in top for top, evidence in tops]
    answer = [evidence[1][0] in top for top, evidence in tops]
    return {"n": len(rows), "start_top5": sum(start), "answer_top5": sum(answer),
            "both_top5": sum(s and a for s, a in zip(start, answer, strict=True)),
            "neither_top5": sum(not s and not a for s, a in zip(start, answer, strict=True)),
            "lookalikes_top5": sum(lookalikes(top, evidence[1][0])
                                   for top, evidence in tops) / len(rows),
            "code": "|".join(sorted({str(row.get("code") or "") for row in rows})),
            **pool_counts(rows, questions, has_pool)}


def named_projects(question: dict, projects: Iterable[str]) -> set[str]:
    """The asked-about projects a question names, by codeword ("Fuciar sync" names
    Project Fuciar)."""
    text = question["question"]
    return {p for p in projects
            if re.search(rf"\b{re.escape(p.removeprefix('Project '))}\b", text)}


def carrier_counts(row: dict, mentions: Mapping[str, str], named: set[str]) -> dict:
    """Notes that carry a mention among the top five, those of them naming a project the
    question names, and carriers in the reranker's pool (None without a pool)."""
    top = row["docs"][:TOP]
    trace = row.get("trace")
    pool = trace.get("pool") if isinstance(trace, dict) else None
    return {"carrier_top5": sum(d in mentions for d in top),
            "same_name_top5": sum(mentions.get(d) in named for d in top if d in mentions),
            "carrier_pool": None if pool is None else sum(d in mentions for d in pool)}


def start_seeded(row: dict, question: dict) -> bool | None:
    """Whether the question's first evidence note is among the seeds of a link method;
    None for a method without seeds."""
    trace = row.get("trace")
    if row["method"] not in SEEDED or not isinstance(trace, dict) or "seeds" not in trace:
        return None
    return question["evidence"][0][0] in trace["seeds"]


def budget_cut(row: dict) -> float | None:
    """For link expansion: evidence within one link of a seed that the 80-chunk budget
    left out of the reranker's pool (linked_recall - pool_recall)."""
    if "linked_recall" not in row or "pool_recall" not in row:
        return None
    return row["linked_recall"] - row["pool_recall"]


def row_measures(row: dict, question: dict, mentions: Mapping[str, str]) -> dict:
    """All five measures of one row."""
    seeded = start_seeded(row, question)
    return {**carrier_counts(row, mentions, named_projects(question, set(mentions.values()))),
            "start_seeded": None if seeded is None else float(seeded),
            "budget_cut": budget_cut(row)}

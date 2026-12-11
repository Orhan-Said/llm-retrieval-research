"""Which note of a two-note question each method ranks, read from the raw retrieval rows.

An opaque-id or alias question names one note (the start) and is answered by a second
note that the first links to. Recall averages the two. This table keeps them apart,
which tells "never found the start" from "found the start and could not reach the
answer" from "had the answer among look-alikes and ranked those first".

A reranking method also records the pool of notes it was offered (30, 80, or the
expanded set of link expansion). The `_pool` columns count the same things in that
pool, which tells "the reranker was never offered the answer" from "it was offered
the answer and ranked other notes first". A method that reranks nothing records no
pool, and its `_pool` cells are None.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

FAMILIES = ("opaque", "alias")
TOP = 5
SERIES = re.compile(r"^([A-Za-z]+)-\d+$")


def family_of(question: dict) -> str | None:
    """`link-following/opaque` or `link-following/alias` for a question whose evidence
    is a start note and an answer note, else None."""
    family = str(question.get("subtype") or "").split("/")[0]
    two = [len(group) for group in question.get("evidence", [])] == [1, 1]
    if question.get("type") == "link-following" and family in FAMILIES and two:
        return f"link-following/{family}"
    return None


def lookalikes(docs: list[str], answer: str) -> int:
    """Notes in the same numbered series as the answer note (INC-1083 and INC-1090),
    not counting the answer itself."""
    series = SERIES.match(answer)
    if not series:
        return 0
    return sum(1 for doc in docs
               if doc != answer and (m := SERIES.match(doc)) and m.group(1) == series.group(1))


def pooled(rows: list[dict]) -> bool:
    """True when every row of a result file records the pool its reranker was offered,
    False when none does. A mix means rows of two kinds were written to one file, which
    no count can describe, so it is refused. It is asked of the whole file, not of one
    question family, because a file whose opaque rows have a pool and whose alias rows
    have none would otherwise pass for two consistent families."""
    has = [isinstance(row.get("trace"), dict) and "pool" in row["trace"] for row in rows]
    if any(has) and not all(has):
        first = rows[0]
        raise ValueError(f"{first['method']} on {first['corpus']}: {sum(has)} of {len(rows)} "
                         "rows record a reranker pool and the others none; rows of two "
                         "kinds were mixed")
    return all(has)


def pool_counts(rows: list[dict], questions: dict[str, dict], has_pool: bool) -> dict:
    """How many start and answer notes the reranker was offered, and the mean number
    of look-alikes beside them; None when the file records no pool."""
    if not has_pool:
        return {"start_pool": None, "answer_pool": None, "lookalikes_pool": None}
    pools = [(row["trace"]["pool"], questions[row["id"]]["evidence"]) for row in rows]
    return {"start_pool": sum(evidence[0][0] in pool for pool, evidence in pools),
            "answer_pool": sum(evidence[1][0] in pool for pool, evidence in pools),
            "lookalikes_pool": sum(lookalikes(pool, evidence[1][0])
                                   for pool, evidence in pools) / len(rows)}


def count(rows: list[dict], questions: dict[str, dict], has_pool: bool) -> dict:
    """The counts of one file and question family; `has_pool` says whether the file's rows
    record a reranker pool."""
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


def two_note(raw: Path, questions: list[dict]) -> list[dict]:
    """One row per result file and question family, sorted by corpus, embedder, method
    and family. `raw` is the folder of retrieval result files."""
    families = {q["id"]: family for q in questions if (family := family_of(q))}
    by_id = {q["id"]: q for q in questions}
    table = []
    for path in sorted(raw.glob("*.jsonl")) if raw.is_dir() else []:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        has_pool = pooled(rows)
        for family in sorted(set(families.values())):
            mine = [row for row in rows if families.get(row["id"]) == family]
            if mine:
                first = mine[0]
                table.append({"corpus": first["corpus"], "embedder": first["embedder"],
                              "method": first["method"], "questions": family,
                              **count(mine, by_id, has_pool)})
    return sorted(table, key=lambda r: (r["corpus"], r["embedder"], r["method"], r["questions"]))

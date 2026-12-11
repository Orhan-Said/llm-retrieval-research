"""Where the evidence sits in a method's full note order, and which groups a question
belongs to.

MRR cannot show an alias gain: it scores the first relevant note, and on an alias
question that is the start note, at rank 1 in most rows. So two-note questions also get
the rank of the answer note on its own (`answer_rank`, `answer_rr`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lrr.next.link_rank.settings import ALIAS, NOT_ALIAS
from lrr.report.two_note import family_of
from lrr.summary import kinds_of


def evidence_ranks(ranked: Sequence[str], evidence: Sequence[Sequence[str]]
                   ) -> list[int | None]:
    """Per evidence group, the 1-based rank of its best note, None when no note of the
    group is in the order."""
    position = {doc: rank for rank, doc in enumerate(dict.fromkeys(ranked), start=1)}
    out: list[int | None] = []
    for group in evidence:
        found = [position[d] for d in group if d in position]
        out.append(min(found) if found else None)
    return out


def complete_rank(ranks: Sequence[int | None]) -> int | None:
    """The rank by which every group is covered, None when one never is."""
    if not ranks or any(r is None for r in ranks):
        return None
    return max(r for r in ranks if r is not None)


def two_note_ranks(question: Mapping, ranked: Sequence[str]) -> dict:
    """Start and answer rank of an opaque or alias question, and 1 / answer rank (0
    when the answer note is not in the order); all None for other questions."""
    if family_of(dict(question)) is None:
        return {"start_rank": None, "answer_rank": None, "answer_rr": None}
    start, answer = evidence_ranks(ranked, question["evidence"])
    return {"start_rank": start, "answer_rank": answer,
            "answer_rr": 1 / answer if answer else 0.0}


def groups(row: Mapping) -> list[str]:
    """`all`, the question's type and family as `lrr.summary.kinds_of` names them, and
    `not-alias` for every question that is not an alias question."""
    kinds = kinds_of(dict(row))
    return ["all", *kinds, *([] if ALIAS in kinds else [NOT_ALIAS])]

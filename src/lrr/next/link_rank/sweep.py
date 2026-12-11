"""The bonus sensitivity sweep, computed offline from the rows of link_bonus and
link_both.

Those rows record, per question, the logit of every candidate chunk before any bonus,
the note of each chunk, and the pool links of the three top notes. That is all the
bonus needs, so every cell of TOP in `SWEEP_TOP` by BETA in `SWEEP_BETA` costs no
reranker call. The two cells at the primary setting must equal the online rows; a
check row says whether they do. Every cell is reported; none is selected afterwards.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lrr import run_retrieval
from lrr.next.link_rank.bonus import offline_docs
from lrr.next.link_rank.settings import BETA, DEPTH, EMBEDDER, SWEEP_BETA, SWEEP_TOP, TOP
from lrr.retrieval.methods import Retrieved


def cell_name(scores: str, top: int, beta: float) -> str:
    return f"sweep/{scores}/top{top}/beta{beta}"


def sweep_rows(bonus_rows: Sequence[Mapping], both_rows: Sequence[Mapping],
               questions: Sequence[Mapping], base: Mapping) -> list[dict]:
    """12 rows per question: plain logits (link_bonus) and context logits (link_both)
    under every setting, scored at depth `DEPTH` like the method rows."""
    evidence = {q["id"]: q["evidence"] for q in questions}
    out = []
    for scores, rows in (("plain", bonus_rows), ("context", both_rows)):
        for row in rows:
            for top in SWEEP_TOP:
                for beta in SWEEP_BETA:
                    docs = offline_docs(row["trace"], top, beta)[:DEPTH]
                    scored = run_retrieval.score(Retrieved(docs, []), evidence[row["id"]])
                    out.append({"corpus": row["corpus"], "method": cell_name(scores, top, beta),
                                "embedder": EMBEDDER, "id": row["id"], "type": row["type"],
                                "subtype": row["subtype"], "docs": docs, **scored,
                                "scores": scores, "top": top, "beta": beta,
                                "primary": top == TOP and beta == BETA, **base})
    return out

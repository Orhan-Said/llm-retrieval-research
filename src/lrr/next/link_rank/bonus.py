"""The link bonus: lift every chunk of a note that a top-ranked note links to.

Cross-encoder logits have no common scale across questions, so the bonus is counted in
standard deviations of the question's own pool: logits become z-scores (population
standard deviation), and every chunk of a boosted note gets `beta` added once. Only
outlinks of the top notes are boosted, because the report item says "linked from a top
result". The same functions order a question online and, from the logits, chunk notes
and top links a trace records, offline for the sensitivity sweep, so the two cannot
drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import sqrt


def zscores(logits: Sequence[float]) -> list[float]:
    """(logit - mean) / sd over the pool, sd with ddof 0. Fewer than two values or no
    spread gives every z 0, so no bonus can be scaled."""
    values = [float(x) for x in logits]
    if len(values) < 2:
        return [0.0] * len(values)
    mean = sum(values) / len(values)
    sd = sqrt(sum((x - mean) ** 2 for x in values) / len(values))
    if sd == 0:
        return [0.0] * len(values)
    return [(x - mean) / sd for x in values]


def descending(scores: Sequence[float]) -> list[int]:
    """Positions, best first; equal scores keep pool order (a stable sort)."""
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def top_notes(chunk_docs: Sequence[str], scores: Sequence[float], top: int) -> list[str]:
    """The first `top` notes of the order, each note placed by its best chunk, as
    `lrr.retrieval.methods.ranked_docs` places them."""
    notes = list(dict.fromkeys(chunk_docs[i] for i in descending(scores)))
    return notes[:top]


def boosted(top: Sequence[str], links: Mapping[str, Sequence[str]],
            pool: Sequence[str]) -> list[str]:
    """Notes linked from a top note, kept if in the pool and not a top note
    themselves, in link order, each once."""
    in_pool, tops = set(pool), set(top)
    found = [n for t in top for n in links.get(t, ()) if n in in_pool and n not in tops]
    return list(dict.fromkeys(found))


def order(chunk_docs: Sequence[str], logits: Sequence[float],
          links: Mapping[str, Sequence[str]], top: int, beta: float) -> list[int]:
    """Positions into the candidate list, best first, after the bonus."""
    scores = zscores(logits)
    if not any(scores):
        return list(range(len(scores)))
    lifted = set(boosted(top_notes(chunk_docs, scores, top), links, chunk_docs))
    final = [z + (beta if chunk_docs[i] in lifted else 0.0) for i, z in enumerate(scores)]
    return descending(final)


def lifted_notes(chunk_docs: Sequence[str], logits: Sequence[float],
                 links: Mapping[str, Sequence[str]], top: int) -> list[str]:
    """The notes `order` boosts; none when the pool has no spread."""
    scores = zscores(logits)
    if not any(scores):
        return []
    return boosted(top_notes(chunk_docs, scores, top), links, chunk_docs)


def offline_docs(trace: Mapping, top: int, beta: float) -> list[str]:
    """The full note order a trace's logits give at another setting, from its
    `chunk_docs`, `logits` and `top_links` (the pool links of its top notes)."""
    docs = trace["chunk_docs"]
    positions = order(docs, trace["logits"], trace["top_links"], top, beta)
    return list(dict.fromkeys(docs[i] for i in positions))

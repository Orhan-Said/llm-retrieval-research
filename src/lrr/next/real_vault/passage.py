"""Whether a shown context holds the passage that answers, not only the right note.

recall@5 is scored at note level, and a note here has about eleven chunks, so a long
hub note is hit by chance more often than in the synthetic vault, where a note is one
chunk. `shown_passage_recall@5` counts a group as covered only if one of the five
shown contexts comes from one of the group's notes and holds at least half of a span
of that note: the writer's span, a verified alternative's quote, or for a backlink
group the first link to the target in the linking note.
"""

from __future__ import annotations

import hashlib

from lrr.next.real_vault.notes import RealVault
from lrr.next.real_vault.quotes import covers
from lrr.next.real_vault.settings import SHOWN_K
from lrr.retrieval.methods import Retrieved

Span = tuple[str, str, int, int]  # note, the span's text in the file, start, end


def _first_link(rv: RealVault, linker: str, target: str) -> list[Span]:
    for found, start, end in rv.link_spans[linker]:
        if found == target:
            return [(linker, rv.raw[linker][start:end], start, end)]
    return []


def group_spans(question: dict, rv: RealVault) -> list[list[Span]]:
    """The spans of each evidence group, read from the files. A stored span whose
    text no longer has its sha256 means the corpus drifted, which stops the run."""
    if question["spans"] is None:
        target = question["source_notes"][0]
        return [_first_link(rv, linker, target) for (linker,) in question["evidence"]]
    out = []
    for group in question["spans"]:
        spans = []
        for s in group:
            text = rv.raw[s["note"]][s["start"]:s["end"]]
            if hashlib.sha256(text.encode()).hexdigest() != s["sha256"]:
                raise ValueError(f"{question['id']}: the span in {s['note']} at {s['start']} "
                                 "no longer matches its sha256; the corpus changed")
            spans.append((s["note"], text, s["start"], s["end"]))
        out.append(spans)
    return out


def locate(doc_text: str, span: Span) -> tuple[int, int] | None:
    """Where a span sits in a document text: at its own offsets when the text is the
    file, else at the first occurrence (the nocode text shifts offsets), else nowhere
    (the span lay in removed code)."""
    _, text, start, end = span
    if doc_text[start:end] == text:
        return start, end
    at = doc_text.find(text)
    return (at, at + len(text)) if at >= 0 else None


def context_span(context: str, doc: str, docs: dict[str, str]) -> tuple[int, int] | None:
    """Offsets of a shown context in its note; contexts are '[note]\\n' + text."""
    prefix = f"[{doc}]\n"
    body = context.removeprefix(prefix)
    at = docs[doc].find(body)
    return (at, at + len(body)) if at >= 0 else None


def passage_recall(result: Retrieved, groups: list[list[Span]], docs: dict[str, str]) -> dict:
    """shown_passage_recall@5, how many of the groups had a span that could be located
    in this condition's text, and how many shown contexts could not be located in their
    note."""
    shown = [(doc, context_span(context, doc, docs))
             for context, doc in zip(result.contexts[:SHOWN_K], result.context_docs[:SHOWN_K],
                                     strict=True)]
    covered, located_groups = 0, 0
    for group in groups:
        spans = [(span[0], at) for span in group
                 if (at := locate(docs[span[0]], span)) is not None]
        located_groups += bool(spans)
        covered += any(doc == note and where is not None and covers(where, at)
                       for doc, where in shown for note, at in spans)
    return {f"shown_passage_recall@{SHOWN_K}": covered / len(groups),
            "passage_groups": located_groups, "groups": len(groups),
            "unlocated_contexts": sum(1 for _, where in shown if where is None)}

"""Passage texts under their note title and heading path.

`chunk_documents` keeps no heading, but each chunk's text is a substring of its note,
so the heading is recovered from the note: the last second-level heading that starts
at or before the chunk. The header is added after chunking, so no variant moves a
chunk boundary, and `check_boundaries` proves it for every text that is embedded.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence

from lrr.corpus import Chunk, count_tokens
from lrr.next.embed_gap.settings import HEADER_GAP, HEADER_SEP

SECOND = re.compile(r"^## (.+)$", re.MULTILINE)
DEEPER = re.compile(r"^###+ ", re.MULTILINE)
RULES = ("P0", "PH", "PHm")


def locate(doc_text: str, chunks: Sequence[Chunk]) -> list[int]:
    """Where each chunk of one note starts in the note. Chunks overlap, so the search
    moves on from the previous chunk's start, not from its end."""
    offsets: list[int] = []
    cursor = 0
    for chunk in chunks:
        found = doc_text.find(chunk.text, cursor)
        if found < 0:
            raise ValueError(f"{chunk.id}: chunk text not found in its note after "
                             f"offset {cursor}")
        offsets.append(found)
        cursor = found + 1
    return offsets


def heading_at(doc_text: str, offset: int) -> str | None:
    """The last '## ' heading whose line begins at or before `offset`. The H1 is the
    note title and is ignored. A deeper heading would make the path ambiguous, so it is
    refused rather than guessed (the vault has none)."""
    if DEEPER.search(doc_text):
        raise ValueError("a '###' heading: the heading path would need more than one level")
    heading = None
    for match in SECOND.finditer(doc_text):
        if match.start() > offset:
            break
        heading = match.group(1).strip()
    return heading


def heading_path(chunk: Chunk, doc_text: str, offset: int) -> tuple[str, ...]:
    """The note title (the file stem that evidence lists use) and, if the chunk starts
    inside a section, that section's heading."""
    heading = heading_at(doc_text, offset)
    return (chunk.doc,) if heading is None else (chunk.doc, heading)


def header_line(path: tuple[str, ...]) -> str:
    return HEADER_SEP.join(path)


def _by_doc(chunks: Sequence[Chunk]) -> dict[str, list[int]]:
    rows: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        rows.setdefault(chunk.doc, []).append(i)
    return rows


def headers(docs: Mapping[str, str], chunks: Sequence[Chunk]) -> list[str]:
    """The header line of every chunk, in chunk order."""
    out = [""] * len(chunks)
    for doc, rows in _by_doc(chunks).items():
        offsets = locate(docs[doc], [chunks[i] for i in rows])
        for i, offset in zip(rows, offsets, strict=True):
            out[i] = header_line(heading_path(chunks[i], docs[doc], offset))
    return out


def headed_texts(docs: Mapping[str, str], chunks: Sequence[Chunk], rule: str) -> list[str]:
    """The text embedded for each chunk: the chunk itself (`P0`), the header and the
    chunk (`PH`), or the header on later chunks only (`PHm`)."""
    if rule not in RULES:
        raise ValueError(f"unknown header rule {rule!r}; known: {', '.join(RULES)}")
    if rule == "P0":
        return [chunk.text for chunk in chunks]
    lines = headers(docs, chunks)
    return [chunk.text if rule == "PHm" and chunk.position == 0
            else line + HEADER_GAP + chunk.text
            for chunk, line in zip(chunks, lines, strict=True)]


def headed_chunks(docs: Mapping[str, str], chunks: Sequence[Chunk]) -> list[Chunk]:
    """New chunks with the `PH` text, for the arm in which every stage sees the header.
    Ids, notes and positions are kept, so scoring is unchanged; tokens are recounted."""
    texts = headed_texts(docs, chunks, "PH")
    return [dataclasses.replace(chunk, text=text, tokens=count_tokens(text))
            for chunk, text in zip(chunks, texts, strict=True)]


def check_boundaries(chunks: Sequence[Chunk], texts: Sequence[str], rule: str) -> None:
    """Every embedded text is its chunk, or a header naming the chunk's note followed
    by the chunk unchanged. Raises on the first that is not."""
    if len(texts) != len(chunks):
        raise ValueError(f"{len(texts)} texts for {len(chunks)} chunks")
    for chunk, embedded in zip(chunks, texts, strict=True):
        plain = rule == "P0" or (rule == "PHm" and chunk.position == 0)
        if plain:
            good = embedded == chunk.text
        else:
            head, gap, body = embedded.partition(HEADER_GAP)
            good = bool(gap) and body == chunk.text and head.startswith(chunk.doc)
        if not good:
            raise ValueError(f"{chunk.id}: the {rule} text is not the chunk under a header")

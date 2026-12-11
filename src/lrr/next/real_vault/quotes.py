"""Check that a quote in a model reply really stands in a note, and where.

Models quote what they read, and a person reads `[[Filters#Due|due filters]]` as
"due filters", `**done**` as "done" and a table row without its pipes. So both the
note and the quote are read through `plain` before the quote is looked up, and the
match is mapped back to character offsets in the file, which is what the question
files store (note id, offsets and sha256), so every span can be checked again
against the pinned checkout.
"""

from __future__ import annotations

import hashlib

from lrr.next.real_vault.notes import LINK
from lrr.next.real_vault.settings import MAX_QUOTE_WORDS, MIN_QUOTE_WORDS

DROPPED = set("*_`")


def _emit(out: list[tuple[str, int]], ch: str, offset: int) -> None:
    if ch in DROPPED:
        return
    if ch == "|":
        ch = " "
    out.extend((low, offset) for low in ch.lower())


def _link(out: list[tuple[str, int]], inner: str, start: int) -> None:
    """A link as it is shown: its display text, else its page with `#` as a space."""
    cut = inner.find("|")
    if cut >= 0:
        for i in range(cut + 1, len(inner)):
            _emit(out, inner[i], start + i)
        return
    for i, ch in enumerate(inner):
        _emit(out, " " if ch == "#" else ch, start + i)


def plain_map(text: str) -> tuple[str, list[int]]:
    """The text as read, folded to lower case with whitespace collapsed, and for each
    of its characters the offset of the raw character it came from."""
    out: list[tuple[str, int]] = []
    links = {m.start(): m for m in LINK.finditer(text)}
    i, line_start = 0, True
    while i < len(text):
        ch = text[i]
        if line_start and ch in " \t>":
            if ch != ">":
                out.append((" ", i))
            i += 1
            continue
        line_start = ch == "\n"
        match = links.get(i)
        if match is not None:
            # An escaped table pipe `\|` still splits page from display text.
            _link(out, match.group(2), match.start(2))
            i = match.end()
            continue
        _emit(out, ch, i)
        i += 1
    plain: list[str] = []
    offsets: list[int] = []
    for ch, offset in out:
        if ch.isspace():
            if plain and plain[-1] != " ":
                plain.append(" ")
                offsets.append(offset)
            continue
        plain.append(ch)
        offsets.append(offset)
    if plain and plain[-1] == " ":
        plain.pop()
        offsets.pop()
    return "".join(plain), offsets


def verify_quote(note_text: str, quote: str) -> tuple[int, int] | None:
    """Raw (start, end) of the quote in the note, or None when it is not there or has
    fewer than `MIN_QUOTE_WORDS` or more than `MAX_QUOTE_WORDS` words."""
    wanted, _ = plain_map(quote)
    if not MIN_QUOTE_WORDS <= len(wanted.split()) <= MAX_QUOTE_WORDS:
        return None
    plain, offsets = plain_map(note_text)
    at = plain.find(wanted)
    if at < 0:
        return None
    return offsets[at], offsets[at + len(wanted) - 1] + 1


def span_record(note: str, text: str, start: int, end: int) -> dict:
    """How a verified span is stored: note id, offsets and the sha256 of the raw text."""
    return {"note": note, "start": start, "end": end,
            "sha256": hashlib.sha256(text[start:end].encode()).hexdigest()}


def covers(context: tuple[int, int], span: tuple[int, int]) -> bool:
    """Whether a shown context holds at least half of a span's characters."""
    overlap = min(context[1], span[1]) - max(context[0], span[0])
    return span[1] > span[0] and 2 * max(0, overlap) >= span[1] - span[0]

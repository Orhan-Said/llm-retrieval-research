"""The sentence that holds a link, and the prefix the reranker sees for a linked note.

An alias question names a note by a nickname that only the linking note's sentence
holds: the answer note never contains it (`lrr.vault.linkq`). link_context shows the
cross-encoder that sentence in front of every chunk of a note that entered the pool
through a link. The rules below are the design's, fixed before any run; they read
`VaultNote.text`, frontmatter included, the string `lrr.vault.parse.parse_note` reads
links from, so a link the graph knows always has a line to quote.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lrr.next.link_rank.settings import MAX_SENTENCE_WORDS, MAX_SOURCES
from lrr.retrieval.index import Index
from lrr.vault.parse import FRONT, WIKILINK, Vault, VaultNote

# A sentence ends at . ! or ? followed by whitespace or the end of the line, read on
# the masked line so that a full stop inside a link ends nothing.
BOUNDARY = re.compile(r"[.!?](?=\s|$)")
WORD = re.compile(r"\S+")
CUT = "..."


@dataclass(frozen=True)
class Source:
    """A note that a pool note was reached from, and the sentence quoted from it."""

    title: str
    direction: str  # "out": the seed links the note; "back": the note links the seed
    sentence: str | None
    capped: bool


@dataclass(frozen=True)
class Prefixes:
    """What one question's linked notes are shown with, and what the trace records."""

    prefixes: dict[str, str]
    sources: dict[str, list[list[str]]]
    capped: list[str]
    no_sentence: list[str]


def mask_links(line: str) -> str:
    """Each link replaced by as many X characters, so offsets stay the same and a link
    counts as one word."""
    return WIKILINK.sub(lambda m: "X" * len(m.group(0)), line)


def _cap(sentence: str, link_at: int, max_words: int) -> tuple[str, bool]:
    """Keep `max_words` words of the masked sentence, starting `max_words // 2` words
    before the link's word (20 at the default 40, as the design fixes) and clamped to
    the sentence ends; cuts fall on whitespace of the masked text, so no cut lands
    inside a link."""
    words = list(WORD.finditer(mask_links(sentence)))
    if len(words) <= max_words:
        return sentence, False
    link_word = next(i for i, w in enumerate(words) if w.end() > link_at)
    first = max(0, min(link_word - max_words // 2, len(words) - max_words))
    last = first + max_words - 1
    kept = sentence[words[first].start():words[last].end()]
    head = f"{CUT} " if first > 0 else ""
    tail = f" {CUT}" if last < len(words) - 1 else ""
    return f"{head}{kept}{tail}", True


def link_sentence(note: VaultNote, target: str, max_words: int = MAX_SENTENCE_WORDS
                  ) -> tuple[str, str, bool] | None:
    """(sentence, where, capped) for the first link to `target` in the note's text,
    preferring the body; where is "body", "frontmatter" or "line" (a list item or a
    heading, taken whole). None when the text holds no link to `target`."""
    text = note.text
    matches = [m for m in WIKILINK.finditer(text) if m.group(1).strip() == target]
    if not matches:
        return None
    front = FRONT.match(text)
    body_start = front.end() if front else 0
    in_body = [m for m in matches if m.start() >= body_start]
    match = in_body[0] if in_body else matches[0]
    line_start = text.rfind("\n", 0, match.start()) + 1
    line_end = text.find("\n", match.end())
    line = text[line_start:line_end if line_end >= 0 else len(text)]
    start, end = match.start() - line_start, match.end() - line_start
    if not in_body:
        where, span = "frontmatter", (0, len(line))
    elif line.lstrip().startswith(("-", "#")):
        where, span = "line", (0, len(line))
    else:
        where, span = "body", _sentence_span(mask_links(line), start, end)
    raw = line[span[0]:span[1]]
    lead = len(raw) - len(raw.lstrip())
    sentence, capped = _cap(raw.strip(), start - span[0] - lead, max_words)
    return sentence, where, capped


def _sentence_span(masked: str, start: int, end: int) -> tuple[int, int]:
    """From just after the last boundary before the link to the first boundary at or
    after its end, inclusive; the line's ends where there is none."""
    stops = list(BOUNDARY.finditer(masked))
    begin = max((b.end() for b in stops if b.end() <= start), default=0)
    finish = min((b.end() for b in stops if b.start() >= end), default=len(masked))
    return begin, finish


def _sources(vault: Vault, note: str, seeds: Sequence[str], max_sources: int
             ) -> list[Source]:
    """Walk the seeds in rank order; a seed that links the note is the source, else a
    seed the note links makes the note its own source."""
    found: list[Source] = []
    for seed in seeds:
        if len(found) == max_sources:
            break
        if note in vault.notes[seed].links:
            source, direction, target = seed, "out", note
        elif seed in vault.notes[note].links:
            source, direction, target = note, "back", seed
        else:
            continue
        quoted = link_sentence(vault.notes[source], target)
        found.append(Source(source, direction, quoted[0] if quoted else None,
                            bool(quoted and quoted[2])))
    return found


def link_sources(vault: Vault, note: str, seeds: Sequence[str],
                 max_sources: int = MAX_SOURCES) -> list[tuple[str, str, str | None]]:
    """(source title, direction, sentence) for at most `max_sources` seeds adjacent to
    `note`, in seed order."""
    return [(s.title, s.direction, s.sentence)
            for s in _sources(vault, note, seeds, max_sources)]


def prefix(sources: Sequence[tuple[str, str, str | None]], title_only: bool = False) -> str:
    """One part per source, `[<source title>] <sentence>`, joined by one space."""
    parts = [f"[{title}]" if title_only or sentence is None else f"[{title}] {sentence}"
             for title, _direction, sentence in sources]
    return " ".join(parts)


def note_prefixes(vault: Vault, pool: Sequence[str], seeds: Sequence[str],
                  title_only: bool = False) -> Prefixes:
    """The prefix of every pool note that is not a seed and has a source, with what
    the trace records about it: its sources, whether a sentence hit the word cap, and
    whether a source held no sentence (it then gives its title only)."""
    prefixes: dict[str, str] = {}
    sources: dict[str, list[list[str]]] = {}
    capped: list[str] = []
    no_sentence: list[str] = []
    seed_set = set(seeds)
    for note in pool:
        if note in seed_set:
            continue
        found = _sources(vault, note, seeds, MAX_SOURCES)
        if not found:
            continue
        prefixes[note] = prefix([(s.title, s.direction, s.sentence) for s in found],
                                title_only)
        sources[note] = [[s.title, s.direction] for s in found]
        if any(s.capped for s in found):
            capped.append(note)
        if any(s.sentence is None for s in found):
            no_sentence.append(note)
    return Prefixes(prefixes, sources, capped, no_sentence)


def reranker_texts(index: Index, chunk_ids: Sequence[int],
                   prefixes: Mapping[str, str]) -> list[str]:
    """What the cross-encoder scores for each candidate chunk: the prefix first, so
    that truncation at 512 tokens cuts the chunk's tail and not the link sentence."""
    out = []
    for i in chunk_ids:
        chunk = index.chunks[i]
        out.append(f"{prefixes[chunk.doc]}\n\n{chunk.text}" if chunk.doc in prefixes
                   else chunk.text)
    return out

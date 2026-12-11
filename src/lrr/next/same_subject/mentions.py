"""The text this follow-up adds: one mention sentence, and aside notes.

Family "mention" inserts one paragraph, a template sentence naming one project,
directly after a note's `# Title` line and changes nothing else, so removing that
paragraph gives the published note back. Family "same" writes aside notes that the
package renders itself, not through `lrr.vault.notes.Writer`, so they register no
fact: fixed frontmatter, a heading, at most one mention, then neutral sentences.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

from lrr.corpus import count_tokens
from lrr.next.same_subject.settings import ASIDE_DIGITS, SENTENCES_PER_PARAGRAPH, TEMPLATES

ASIDE_FRONT = "---\ntype: aside\ntags:\n- aside\n---\n\n"
# A project as a template names it: "Project X" or "[[Project X]]".
NAMED = r"(?:\[\[)?Project [A-Z][a-z]+(?:\]\])?"
TEMPLATE = re.compile("|".join(
    re.escape(t).replace(re.escape("{p}"), f"({NAMED})") for t in TEMPLATES))
NAME = re.compile(r"(?:\[\[)?(Project [A-Z][a-z]+)(?:\]\])?")


def render(project: str, mode: str, template: int) -> str:
    """The mention sentence: "Project X" in text mode, "[[Project X]]" in link mode."""
    if mode not in ("text", "link"):
        raise ValueError(f"mode {mode!r}: text or link")
    name = f"[[{project}]]" if mode == "link" else project
    return TEMPLATES[template].format(p=name)


def is_mention(paragraph: str) -> bool:
    return TEMPLATE.fullmatch(paragraph) is not None


def mentioned(sentence: str) -> str:
    """The project a mention sentence names."""
    match = NAME.search(sentence)
    if match is None or not is_mention(sentence):
        raise ValueError(f"{sentence!r} is not a mention sentence")
    return match.group(1)


def without_name(sentence: str) -> str:
    """The sentence with the project removed: what the stem and leak checks read, because
    the project's own name is meant to be there."""
    return NAME.sub("", sentence)


def heading(title: str) -> str:
    return f"\n# {title}\n\n"


def insert_after_title(text: str, title: str, sentence: str) -> str:
    """The note with `sentence` as a new paragraph right after its title line."""
    mark = heading(title)
    if text.count(mark) != 1:
        raise ValueError(f"{title}: the title line is not found exactly once")
    at = text.index(mark) + len(mark)
    return f"{text[:at]}{sentence}\n\n{text[at:]}"


def strip_mention(text: str, title: str) -> tuple[str, str | None]:
    """The note without the paragraph after its title if that paragraph is a mention,
    and the mention; the note unchanged and None otherwise."""
    mark = heading(title)
    if mark not in text:
        return text, None
    at = text.index(mark) + len(mark)
    end = text.find("\n\n", at)
    if end < 0:
        return text, None
    paragraph = text[at:end]
    if not is_mention(paragraph):
        return text, None
    return text[:at] + text[end + 2:], paragraph


def aside_title(number: int) -> str:
    return f"Aside {number:0{ASIDE_DIGITS}d}"


def assemble(title: str, sentence: str | None, pool_sentences: Sequence[str]) -> str:
    blocks = [sentence] if sentence else []
    for start in range(0, len(pool_sentences), SENTENCES_PER_PARAGRAPH):
        blocks.append(" ".join(pool_sentences[start:start + SENTENCES_PER_PARAGRAPH]))
    return f"{ASIDE_FRONT}# {title}\n\n" + "\n\n".join(blocks) + "\n"


def aside_text(title: str, sentence: str | None, target_tokens: int, pool: Sequence[str],
               rng: random.Random, sizing: str | None = None) -> str:
    """An aside of at least `target_tokens` o200k tokens: frontmatter, heading, the
    mention if any, then pool sentences in a shuffled cycle, five to a paragraph.
    `sizing` is the sentence the length is measured with (the text-mode mention), so
    that the text and link asides of one position differ only by the brackets."""
    measure = sizing if sizing is not None else sentence
    order = rng.sample(list(pool), len(pool))
    chosen: list[str] = []
    estimate = count_tokens(assemble(title, measure, []))
    while True:
        while estimate < target_tokens:
            piece = order[len(chosen) % len(order)]
            chosen.append(piece)
            estimate += count_tokens(" " + piece)
        if count_tokens(assemble(title, measure, chosen)) >= target_tokens:
            return assemble(title, sentence, chosen)
        estimate = target_tokens - 1  # the estimate fell short: add one more sentence


def aside_parts(text: str) -> tuple[str | None, str | None, list[str]]:
    """An aside's heading line, its mention and its pool sentences, for the proof; the
    heading is None when the text does not start with the aside frontmatter."""
    if not text.startswith(ASIDE_FRONT):
        return None, None, []
    head, _, rest = text[len(ASIDE_FRONT):].partition("\n\n")
    blocks = [b for b in rest.rstrip("\n").split("\n\n") if b]
    mention = blocks[0] if blocks and is_mention(blocks[0]) else None
    pool_blocks = blocks[1:] if mention else blocks
    return head, mention, [s for block in pool_blocks for s in split_sentences(block)]


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(block: str) -> list[str]:
    return [s for s in SENTENCE_END.split(block.strip()) if s]

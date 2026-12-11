"""Proof checks on the added words: no leak (6), the questions (9), the added titles
(10) and each name's share of chunks (11). See `proof.py` for the whole list.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache

from lrr.corpus import chunk_documents, load_questions, questions_sha
from lrr.next.common import PUBLISHED_RETRIEVAL
from lrr.next.same_subject.build import Built
from lrr.next.same_subject.dfrows import project_rows
from lrr.next.same_subject.mentions import aside_parts
from lrr.next.same_subject.proof import Disk, row
from lrr.next.same_subject.settings import (
    ALLOWED_STEMS,
    CHUNK,
    EMBEDDER,
    GHOSTS,
    MIN_ANSWER,
    MONTHS,
    PUBLISHED_CORPORA,
    S_CHUNKS,
    SHARE_TOLERANCE,
    WEEKDAYS,
)
from lrr.next.same_subject.stems import question_stems, stems
from lrr.vault.build import make
from lrr.vault.world import ALIASES

DIGIT = re.compile(r"\d")
CALENDAR = re.compile(rf"\b(?:{'|'.join((*WEEKDAYS, *MONTHS))})\b", re.IGNORECASE)
GHOST = re.compile(rf"\b(?:{'|'.join(GHOSTS)})\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def asked() -> frozenset[str]:
    return question_stems(load_questions("vault-S"))


@lru_cache(maxsize=1)
def answer_pattern() -> re.Pattern[str]:
    answers = sorted({a.lower() for q in load_questions("vault-S")
                      for a in q.get("answer", []) if len(a) >= MIN_ANSWER}, key=len,
                     reverse=True)
    return re.compile(rf"(?<!\w)(?:{'|'.join(map(re.escape, answers))})(?!\w)")


def bare(sentence: str, projects: Iterable[str]) -> str:
    """The sentence without the asked-about project it is meant to name."""
    out = sentence
    for project in projects:
        out = out.replace(f"[[{project}]]", "").replace(project, "")
    return out


def leaks(sentence: str, projects: Iterable[str]) -> list[str]:
    """What an added sentence holds that it may not: an answer, a nickname, a digit, a
    weekday or month, a ghost project, or a stem a question shares beyond the allowed."""
    text = bare(sentence, projects)
    low = text.lower()
    found = [f"answer {m.group(0)!r}" for m in answer_pattern().finditer(low)]
    found += [f"nickname {a!r}" for a in ALIASES if a.lower() in low]
    found += ["digit"] if DIGIT.search(text) else []
    found += [f"date word {m.group(0)!r}" for m in CALENDAR.finditer(text)]
    found += [f"ghost {m.group(0)!r}" for m in GHOST.finditer(sentence)]
    extra = (stems([text])[0] & asked()) - ALLOWED_STEMS
    found += [f"question stems {sorted(extra)}"] if extra else []
    return found


def added_sentences(built: Built, disk: Disk) -> set[str]:
    """Every distinct sentence the variant added: mentions, and aside sentences."""
    out = {m for m in disk.added.values() if m is not None}
    if built.variant.family == "same":
        for path in disk.added:
            out |= set(aside_parts(disk.files[path])[2])
    return out


def no_leak(built: Built, disk: Disk) -> dict:
    """6: no added sentence holds anything a question could match beyond its project."""
    sentences = sorted(added_sentences(built, disk))
    bad = [f"{s!r}: {', '.join(found)}" for s in sentences
           if (found := leaks(s, built.df_s))]
    return row(built.variant.label, "no_leak", len(sentences), bad)


def published_shas() -> dict[str, str]:
    """The question-file hash of each published vault file of the embedder used here."""
    out = {}
    for corpus in PUBLISHED_CORPORA:
        for path in sorted(PUBLISHED_RETRIEVAL.glob(f"{corpus}__*__{EMBEDDER}.jsonl")):
            with path.open(encoding="utf-8") as handle:
                out[path.name] = json.loads(handle.readline())["questions_sha"]
    return out


def questions_unchanged(built: Built, disk: Disk) -> dict:
    """9: the question file is the one every published file was scored on, and every
    evidence note exists in the variant."""
    mine = questions_sha("vault-S")
    shas = published_shas()
    bad = [name for name, sha in shas.items() if sha != mine]
    titles = {disk.title(p) for p in disk.files}
    evidence = sorted({doc for q in load_questions("vault-S") for group in q["evidence"]
                       for doc in group})
    bad += [f"missing evidence {t}" for t in evidence if t not in titles]
    return row(built.variant.label, "questions_unchanged", len(shas) + len(evidence), bad,
               f"{len(shas)} published files")


@lru_cache(maxsize=1)
def xl_titles() -> frozenset[str]:
    return frozenset(n.title for n in make("XL")[1])


def titles_unique(built: Built, disk: Disk) -> dict:
    """10: an added title is new, unique, names no ghost and shares no question stem."""
    published = {disk.title(p) for p in built.published}
    added = [disk.title(p) for p in disk.added if disk.title(p) not in published]
    bad = [t for t in added if t in xl_titles() or GHOST.search(t)
           or (stems([t])[0] & asked()) - ALLOWED_STEMS]
    if len(set(added)) != len(added):
        bad.append("added titles repeat")
    return row(built.variant.label, "titles_unique", len(added), bad,
               "" if added else "no added titles")


def planned_share(df_s: int, mentions: int, base_chunks: int) -> float:
    return ((df_s + mentions) / base_chunks) / (df_s / S_CHUNKS)


def df_as_planned(built: Built, disk: Disk) -> dict:
    """11: each codeword's chunk df is its vault-S df plus its mentions, so every
    mention sits in one chunk, and its share against vault-S is within the tolerance
    of the plan."""
    chunks = chunk_documents({disk.title(p): t for p, t in disk.files.items()}, *CHUNK)
    rows = project_rows(built.variant.label, chunks, built.df_s, built.counts)
    bad = []
    for line in rows:
        project = f"Project {line['word']}"
        plan = planned_share(built.df_s[project], built.counts.get(project, 0),
                             built.base_chunks)
        if (line["chunk_df"] != line["planned_df"]
                or abs(line["share_vs_s"] / plan - 1) > SHARE_TOLERANCE):
            bad.append(f"{project} df {line['chunk_df']} planned {line['planned_df']}, "
                       f"share {line['share_vs_s']:.4f} planned {plan:.4f}")
    note = f"{len(chunks)} chunks, {built.base_chunks} before the mentions"
    return row(built.variant.label, "df_as_planned", len(rows), bad, note)


"""Wording checks and leakage measures for the real-vault questions, with no model.

A question that copies the note's words favours keyword search. The writer is held
to a run of at most four copied words (`shared_run`); afterwards `excess_overlap`
measures how many of a question's content words its evidence holds beyond what notes
of the same length hold, so that long notes, which match more words by chance, do not
pass for leakage. Matching uses an in-memory FTS5 table with the index's tokenizer, so
"sorted" matches "sort" exactly when BM25 would match it.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from lrr.corpus import check_evidence
from lrr.next.real_vault.quotes import plain_map
from lrr.next.real_vault.settings import BASELINE_SETS, QUESTION_FILES, QUESTIONS_DIR
from lrr.retrieval.index import _token_char, query_terms

REQUIRED = ("id", "type", "subtype", "family", "question", "answer", "answer_ids",
            "answer_kind", "reference", "evidence", "spans", "source_notes", "draw", "link",
            "answer_in_code", "added", "written_by", "checked_by", "version")


def content_terms(text: str) -> list[str]:
    """The query terms of `text` that are not English stop words, in order."""
    return [term for term in query_terms(text) if term not in ENGLISH_STOP_WORDS]


def _table(texts: list[str]) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE t USING fts5(text, tokenize='porter unicode61')")
    db.executemany("INSERT INTO t(text) VALUES (?)", [(text,) for text in texts])
    return db


def _matches(db: sqlite3.Connection, terms: list[str]) -> bool:
    """Whether any row holds the terms as one phrase (a single term is a phrase)."""
    phrase = '"' + " ".join(term.replace('"', '""') for term in terms) + '"'
    return db.execute("SELECT 1 FROM t WHERE t MATCH ? LIMIT 1", (phrase,)).fetchone() \
        is not None


def phrase_in(texts: list[str], phrase: str) -> bool:
    """Whether one of the texts holds every query term of `phrase`, in order and
    adjacent, under the index tokenizer. A phrase without terms is held nowhere."""
    terms = query_terms(phrase)
    return bool(terms) and _matches(_table(texts), terms)


def names_title(question: str, title: str) -> bool:
    """Whether the question names the title: all of its terms as one phrase."""
    return phrase_in([question], title)


def term_overlap(question: str, texts: list[str]) -> float:
    """Share of the question's content terms that at least one text matches."""
    terms = content_terms(question)
    if not terms:
        return 0.0
    db = _table(texts)
    return sum(_matches(db, [term]) for term in terms) / len(terms)


def baseline_sets(evidence: list[str], tokens: dict[str, int], sets: int) -> list[list[str]]:
    """Set j holds, for each evidence note, the j-th nearest non-evidence note in token
    count, ties broken by id. No seed is needed."""
    others = [note for note in tokens if note not in set(evidence)]
    nearest = {note: sorted(others, key=lambda o, n=note: (abs(tokens[o] - tokens[n]), o))
               for note in evidence}
    return [[nearest[note][j] for note in evidence] for j in range(sets)]


def excess_overlap(question: str, evidence: list[list[str]], docs: dict[str, str],
                   tokens: dict[str, int]) -> dict:
    """Overlap with the evidence notes, with each length-matched baseline set, their
    mean, and the excess of the first over the mean."""
    notes = list(dict.fromkeys(note for group in evidence for note in group))
    overlap = term_overlap(question, [docs[n] for n in notes])
    baselines = [term_overlap(question, [docs[n] for n in chosen])
                 for chosen in baseline_sets(notes, tokens, BASELINE_SETS)]
    baseline = sum(baselines) / len(baselines)
    return {"overlap": overlap, "baselines": baselines, "baseline": baseline,
            "excess_overlap": overlap - baseline}


def words(text: str) -> list[str]:
    """The words of text as read (links by their display text), lower case, in order,
    split where the index tokenizer splits."""
    plain, _ = plain_map(text)
    out: list[str] = []
    current: list[str] = []
    for ch in f"{plain} ":
        if _token_char(ch):
            current.append(ch)
        elif current:
            out.append("".join(current))
            current = []
    return out


def title_spans(asked: list[str], titles: set[str]) -> list[tuple[int, int]]:
    """Where the question's words spell a whole note title: (start, end) word offsets."""
    names = {tuple(words(title)) for title in titles} - {()}
    return [(i, i + len(name)) for name in names for i in range(len(asked) - len(name) + 1)
            if tuple(asked[i:i + len(name)]) == name]


def shared_run(question: str, text: str, titles: set[str]) -> int:
    """The longest run of consecutive question words that the text holds as
    consecutive words. A run that lies within a whole title the question names does
    not count (by the design, naming a page is not copying its prose); a run that is only
    part of a title, with the rest of the title not asked, does."""
    asked, held = words(question), words(text)
    starts: dict[str, list[int]] = {}
    for position, word in enumerate(held):
        starts.setdefault(word, []).append(position)
    named = title_spans(asked, titles)
    best = 0
    for i in range(len(asked)):
        for length in range(len(asked) - i, best, -1):
            run = tuple(asked[i:i + length])
            found = any(tuple(held[p:p + length]) == run for p in starts.get(run[0], []))
            if found and not any(s <= i and i + length <= e for s, e in named):
                best = length
                break
    return best


def _shingles(text: str, size: int) -> set[tuple[str, ...]]:
    found = words(text)
    return {tuple(found[i:i + size]) for i in range(len(found) - size + 1)}


def duplicate_map(docs: dict[str, str], size: int) -> dict[str, list[str]]:
    """For each note, the other notes that share a passage of `size` words with it:
    included blocks and changelog entries restate a page, and the challenger must
    read those notes first."""
    shingles = {note: _shingles(text, size) for note, text in docs.items()}
    return {note: [other for other in docs if other != note and mine & shingles[other]]
            for note, mine in shingles.items()}


def check_question(question: dict) -> None:
    """Every field of the schema is present and the evidence groups are disjoint."""
    for field in REQUIRED:
        if field not in question:
            raise ValueError(f"{question.get('id')}: lacks {field!r}")
    check_evidence(question)


def question_path(version: str, folder: Path = QUESTIONS_DIR) -> Path:
    return folder / QUESTION_FILES[version]


def questions_sha(path: Path) -> str:
    """sha256 of a question file, stored in every row scored against it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_real_questions(version: str, folder: Path = QUESTIONS_DIR) -> list[dict]:
    path = question_path(version, folder)
    found = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    for question in found:
        check_question(question)
    return found

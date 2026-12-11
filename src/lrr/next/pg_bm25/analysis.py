"""The client-side text forms the analysis stores need: FTS5's split of a text, FTS5's
own token stream, the stop-word filter of Postgres's english configuration, and the
subgroup of questions that hold a hyphenated number.

Every form is made with SQLite's own tokenizer or with the textsearch server's own
dictionary, so a difference between stores comes from the engines and not from a
re-implementation of their tokenizers.
"""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import Sequence
from typing import Any, Protocol

from lrr.next.pg_bm25.settings import HYPHEN_NUMBER


class Executes(Protocol):
    def execute(self, query: Any, params: Any = ..., /) -> Any: ...


def _token_char(ch: str) -> bool:
    """FTS5's unicode61 token characters. Repeats `lrr.retrieval.index._token_char`, a
    private helper of that module, so a change there must be made here as well."""
    category = unicodedata.category(ch)
    return category[0] in "LN" or category in ("Co", "Mn")


def presplit(text: str) -> str:
    """The text with every character FTS5 keeps out of its tokens replaced by a space,
    so that Postgres's parser sees FTS5's split (INC-1083 becomes INC 1083)."""
    return "".join(ch if _token_char(ch) else " " for ch in text)


def fts5_tokens(texts: Sequence[str], porter: bool = True) -> list[list[str]]:
    """FTS5's token stream of each text, in order and with duplicates: an in-memory
    FTS5 table read back through fts5vocab's instance view, ordered by offset. Porter
    does not change the number of tokens, so the two streams align position by
    position."""
    tokenizer = "porter unicode61" if porter else "unicode61"
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE VIRTUAL TABLE t USING fts5(body, tokenize='{tokenizer}')")
    db.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)",
                   [(i + 1, text) for i, text in enumerate(texts)])
    db.execute("CREATE VIRTUAL TABLE v USING fts5vocab(t, 'instance')")
    out: list[list[str]] = [[] for _ in texts]
    for doc, term in db.execute("SELECT doc, term FROM v ORDER BY doc, offset"):
        out[int(doc) - 1].append(str(term))
    db.close()
    return out


def fts5_query_tokens(terms: Sequence[str]) -> list[str]:
    """FTS5's tokens of the study's query words, one word at a time and duplicates
    kept: two words with one stem count twice, as FTS5 matches each quoted word."""
    return [token for tokens in fts5_tokens(list(terms)) for token in tokens]


def drop_stop(stems: Sequence[str], raw: Sequence[str], stop: frozenset[str]) -> list[str]:
    """The stemmed tokens whose raw form is not a stop word."""
    if len(stems) != len(raw):
        raise ValueError("stemmed and raw token streams must align position by position")
    return [stem for stem, word in zip(stems, raw, strict=True) if word not in stop]


STOP_QUERY = ("SELECT t FROM unnest(%s::text[]) AS t "
              "WHERE ts_lexize('english_stem', t) = '{}'::text[]")


def stop_set(conn: Executes, vocab: Sequence[str]) -> frozenset[str]:
    """The raw tokens that the english configuration removes: those for which the
    server's english stemmer returns an empty array."""
    words = sorted(set(vocab))
    rows = conn.execute(STOP_QUERY, (words,)).fetchall()
    return frozenset(str(row[0]) for row in rows)


def hyphen_number(question: str) -> bool:
    """Whether the question holds a word character, a hyphen and a digit (INC-1083),
    which Postgres's parser reads as a signed integer."""
    return HYPHEN_NUMBER.search(question) is not None

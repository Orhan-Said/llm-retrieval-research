"""Chunk df rows: how common each asked-about project name, each template word and
each question word is in a vault, against vault-S.

A project row's `share_vs_s` is its share of chunks divided by its vault-S share: 1.0
means the name is as common as in the small vault, 1/80 is what published vault-XL
gives it. These rows are the df table of the summary and the guard of the report's
sentence that each name keeps its share.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache

from lrr.corpus import Chunk, chunk_documents
from lrr.next.same_subject.settings import (
    ALLOWED_STEMS,
    CHUNK,
    QUESTION_WORDS,
    S_CHUNKS,
    TEMPLATES,
)
from lrr.next.same_subject.stems import chunk_df

PROJECT = "Project "


def template_words() -> tuple[str, ...]:
    """The surface words of the templates that are not allowed function words."""
    words = (w for t in TEMPLATES for w in re.findall(r"[a-z]+", t.format(p="").lower()))
    return tuple(dict.fromkeys(w for w in words if w not in ALLOWED_STEMS))


@lru_cache(maxsize=1)
def s_word_df() -> dict[str, int]:
    """Vault-S chunk df of the template and question words."""
    from lrr.next.same_subject.build import S_ROOT, read_files

    texts = {path.rsplit("/", 1)[-1].removesuffix(".md"): text
             for path, text in read_files(S_ROOT).items()}
    return chunk_df(chunk_documents(texts, *CHUNK), [*template_words(), *QUESTION_WORDS])


def _line(label: str, word: str, kind: str, df: int, chunks: int, s_df: int,
          planned: int | None) -> dict:
    share = df / chunks
    return {"label": label, "word": word, "kind": kind, "chunk_df": df, "chunks": chunks,
            "share": share, "share_vs_s": share / (s_df / S_CHUNKS) if s_df else None,
            "planned_df": planned}


def project_rows(label: str, chunks: Sequence[Chunk], df_s: Mapping[str, int],
                 counts: Mapping[str, int] | None) -> list[dict]:
    """One row per asked-about project; `counts` None for a vault without mentions,
    whose planned df is the vault-S df."""
    words = {p: p.removeprefix(PROJECT) for p in df_s}
    found = chunk_df(chunks, list(words.values()))
    return [_line(label, words[p], "project", found[words[p]], len(chunks), df_s[p],
                  df_s[p] + (counts or {}).get(p, 0)) for p in sorted(df_s)]


def word_rows(label: str, chunks: Sequence[Chunk]) -> list[dict]:
    """Template and question words, against their vault-S df."""
    reference = s_word_df()
    found = chunk_df(chunks, [*template_words(), *QUESTION_WORDS])
    return ([_line(label, w, "template", found[w], len(chunks), reference[w], None)
             for w in template_words()]
            + [_line(label, w, "question_word", found[w], len(chunks), reference[w], None)
               for w in QUESTION_WORDS])

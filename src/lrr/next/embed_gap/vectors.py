"""Vectors of every query and passage variant, and the checks on them.

All embedding goes through `lrr.embed.embed`, so the published key, model and
revision decide each vector. A cached file is always read; a new one is written only
when the caller asks (`write`), because a trial run must not add files under data/.
The shifted and perturbed kinds are made here from existing vectors, each as a new
array: no function changes the arrays it is given.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from lrr import embed as embed_module
from lrr.bench.probe_ann import sample_ids
from lrr.corpus import Chunk
from lrr.next.embed_gap.settings import (
    E5_PASSAGE,
    EMBEDDER,
    MAX_WORDPIECE,
    MODEL_OF,
    NOINST,
    PASSAGE_MODEL,
)
from lrr.next.embed_gap.text import check_boundaries, headed_texts


def cache_file(texts: Sequence[str], name: str, query: bool) -> Path:
    """The file `lrr.embed.embed` reads and writes for these texts; the key is the
    same expression, so a test holds the two together."""
    prefix = embed_module.EMBEDDERS[name][2] if query else ""
    key = hashlib.sha256(
        ("\x1f".join([name, embed_module.EMBEDDERS[name][1], prefix, *texts])).encode()
    ).hexdigest()[:24]
    return embed_module.CACHE / f"{name}-{key}.npy"


def embed_cached(texts: Sequence[str], name: str, query: bool,
                 write: bool) -> tuple[np.ndarray, str, bool]:
    """Vectors, the cache file name, and whether the file was there. A missing file
    is written only when `write` is set."""
    path = cache_file(texts, name, query)
    hit = path.exists()
    vectors = embed_module.embed(list(texts), name, query=query, cache=hit or write)
    return vectors, path.name, hit


def passage_texts(docs: Mapping[str, str], chunks: Sequence[Chunk], rule: str) -> list[str]:
    """The text embedded for each chunk under a passage variant."""
    if rule == "EP":
        return [E5_PASSAGE + chunk.text for chunk in chunks]
    texts = headed_texts(docs, chunks, rule)
    check_boundaries(chunks, texts, rule)
    return texts


def later_only(chunks: Sequence[Chunk], plain: np.ndarray, headed: np.ndarray) -> np.ndarray:
    """PHm without new embedding: a later chunk has the same headed text under PH and
    PHm, a first chunk the same plain text under P0 and PHm."""
    later = np.array([chunk.position > 0 for chunk in chunks])
    return np.where(later[:, None], headed, plain).astype(np.float32)


def passage_vectors(docs: Mapping[str, str], chunks: Sequence[Chunk], rule: str,
                    write: bool = False) -> tuple[np.ndarray, str, bool]:
    """Vectors of one passage variant, its cache file name and whether it was cached."""
    if rule == "PHm":
        plain, plain_file, plain_hit = passage_vectors(docs, chunks, "P0", write)
        headed, headed_file, headed_hit = passage_vectors(docs, chunks, "PH", write)
        return (later_only(chunks, plain, headed), f"{plain_file}|{headed_file}",
                plain_hit and headed_hit)
    return embed_cached(passage_texts(docs, chunks, rule), PASSAGE_MODEL[rule], False, write)


def query_vectors(questions: Sequence[str], variant: str, write: bool = False) -> np.ndarray:
    """QI with the bge instruction, Q0 the same model fed the bare question (the same
    strings `bge-base-noinst` embeds inside the methods), EQ e5 with 'query: '. QS is
    made from QI by `centroid_shift`."""
    if variant == "Q0":
        return embed_cached(questions, EMBEDDER, False, write)[0]
    if variant not in ("QI", "EQ"):
        raise ValueError(f"no embedded query variant {variant!r}")
    return embed_cached(questions, MODEL_OF[variant], True, write)[0]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def centroid_shift(queries: np.ndarray, passages: np.ndarray) -> np.ndarray:
    """Each query moved by the difference between the passage centroid and the mean
    of the other queries (leave one out), then made unit length."""
    q = np.asarray(queries, dtype=np.float64)
    others = (q.sum(axis=0) - q) / (len(q) - 1)
    return _unit(q - others + np.asarray(passages, dtype=np.float64).mean(axis=0))


def shift_by(vectors: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Every vector moved by one offset, then made unit length."""
    return _unit(np.asarray(vectors, dtype=np.float64) + np.asarray(delta, dtype=np.float64))


def perturb(vectors: np.ndarray, a: float, seed: int) -> np.ndarray:
    """Each vector mixed with a random unit direction orthogonal to it, weight `a`.
    The same seed gives the same directions for every `a`, so the grid moves one
    chunk along one path."""
    h = np.asarray(vectors, dtype=np.float64)
    u = np.random.default_rng(seed).standard_normal(h.shape)
    u = u - (u * h).sum(axis=1, keepdims=True) / (h * h).sum(axis=1, keepdims=True) * h
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    return _unit(h + a * u)


def wordpiece_counter(name: str) -> Callable[[Sequence[str]], list[int]]:
    """Wordpieces per text, without special tokens, from the model's own tokenizer."""
    tokenizer = embed_module._model(name).tokenizer

    def count(texts: Sequence[str]) -> list[int]:
        ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [len(row) for row in ids]

    return count


def check_lengths(texts: Sequence[str], limit: int = MAX_WORDPIECE,
                  count: Callable[[Sequence[str]], list[int]] | None = None) -> int:
    """The longest text in wordpieces; above `limit` the model would truncate it, so
    the run stops."""
    counts = (count or wordpiece_counter(EMBEDDER))(texts)
    longest = max(counts)
    if longest > limit:
        raise ValueError(f"a text of {longest} wordpieces exceeds the limit of {limit}")
    return longest


def min_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Lowest row-wise cosine of two matrices of unit vectors."""
    return float((np.asarray(a, dtype=np.float64) * np.asarray(b, dtype=np.float64))
                 .sum(axis=1).min())


def check_noinst(questions: Sequence[str]) -> dict:
    """Q0 inside the methods (`bge-base-noinst`, query=True) and outside them
    (`bge-base`, query=False) must be the same vectors."""
    inside = embed_module.embed(list(questions), NOINST, query=True, cache=False)
    outside = embed_module.embed(list(questions), EMBEDDER, query=False, cache=False)
    return {"min_cosine": min_cosine(inside, outside), "n": len(questions)}


def check_cache(texts: Sequence[str], cached: np.ndarray, name: str, count: int,
                seed: int) -> dict:
    """Re-embed a seeded sample without the cache and compare with the cached rows,
    since the cache key names neither device nor library versions."""
    rows = sample_ids(len(texts), min(count, len(texts)), seed)
    fresh = embed_module.embed([texts[i] for i in rows], name, cache=False)
    return {"min_cosine": min_cosine(fresh, cached[rows]), "n": len(rows)}


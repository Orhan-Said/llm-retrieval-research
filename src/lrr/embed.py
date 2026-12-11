"""Local embedding and reranking models, pinned by revision, with a disk cache."""

from __future__ import annotations

import hashlib
import time
from functools import lru_cache

import numpy as np
import torch

from lrr.corpus import ROOT

EMBEDDERS = {
    # name: (hub id, pinned revision, query prefix)
    "bge-base": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
                 "Represent this sentence for searching relevant passages: "),
    "bge-small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                  "Represent this sentence for searching relevant passages: "),
    # The two entries below are read by lrr.next.embed_gap only.
    # Same model and revision as bge-base, queries without the instruction. Passages
    # are embedded under "bge-base" either way.
    "bge-base-noinst": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
                        ""),
    # A model trained with a prefix on both sides. `embed` adds the query prefix; the
    # caller adds "passage: " to the passages before it embeds them.
    "e5-base": ("intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", "query: "),
}
RERANKER = ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e")
CACHE = ROOT / "data" / "cache" / "embeddings"


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import SentenceTransformer
    hub, revision, _ = EMBEDDERS[name]
    return SentenceTransformer(hub, revision=revision, device=device())


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    hub, revision = RERANKER
    return CrossEncoder(hub, revision=revision, device=device(), max_length=512)


def embed(texts: list[str], name: str = "bge-base", query: bool = False,
          cache: bool = True) -> np.ndarray:
    """Unit-length float32 vectors. Passages are cached on disk by content hash."""
    prefix = EMBEDDERS[name][2] if query else ""
    key = hashlib.sha256(
        ("\x1f".join([name, EMBEDDERS[name][1], prefix, *texts])).encode()
    ).hexdigest()[:24]
    path = CACHE / f"{name}-{key}.npy"
    if cache and path.exists():
        return np.load(path)
    vectors = _model(name).encode([prefix + t for t in texts], batch_size=64,
                                  normalize_embeddings=True, show_progress_bar=False)
    vectors = np.asarray(vectors, dtype=np.float32)
    if cache:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
    return vectors


def rerank(query: str, passages: list[str]) -> np.ndarray:
    """Cross-encoder relevance scores, one per passage (higher is better)."""
    if not passages:
        return np.zeros(0, dtype=np.float32)
    scores = _reranker().predict([(query, p) for p in passages], batch_size=16,
                                 show_progress_bar=False)
    return np.asarray(scores, dtype=np.float32)


def timed_embed(texts: list[str], name: str = "bge-base") -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    vectors = embed(texts, name, cache=False)
    return vectors, time.perf_counter() - start

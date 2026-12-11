"""Cross-encoder logits and pair lengths from the one cached reranker.

`lrr.embed.rerank` returns the model's default activation, a sigmoid for
bge-reranker-v2-m3, and float32 sigmoids saturate near 1, so tied scores could order a
pool by position. The bonus needs a scale that does not saturate, so this module asks
the same cached model for raw logits. An `activation_fn` passed to `predict` is local to
the call in sentence-transformers 6.3.0, so graph_expand, re-run in the same process,
keeps its sigmoid. The private `_reranker` is imported because the model is held by its
`lru_cache`; a second copy would cost 2.27 GB and might land on another device.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from lrr.embed import _reranker
from lrr.next.link_rank.settings import RERANK_BATCH


def logits(question: str, passages: Sequence[str]) -> np.ndarray:
    """One float32 logit per passage, before any activation."""
    if not passages:
        return np.zeros(0, dtype=np.float32)
    scores = _reranker().predict([(question, p) for p in passages], batch_size=RERANK_BATCH,
                                 show_progress_bar=False, activation_fn=torch.nn.Identity())
    return np.asarray(scores, dtype=np.float32)


def pair_tokens(question: str, texts: Sequence[str]) -> list[int]:
    """XLM-R tokens of each (question, text) pair, special tokens included and nothing
    truncated, so a pair the model cuts at 512 can be counted."""
    if not texts:
        return []
    encoded = _reranker().tokenizer([question] * len(texts), list(texts), truncation=False)
    return [len(ids) for ids in encoded["input_ids"]]

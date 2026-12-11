"""Stand-ins for the embed_gap tests: an encoder that needs no model, and a vector
store that answers with an exact scan over what it was built with."""

from __future__ import annotations

import numpy as np


class FakeEncoder:
    """Encodes a text as (len(text), 1) scaled to unit length, and tokenizes by
    splitting on spaces, so cache keys and lengths can be checked without a model."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def encode(self, texts, **_kwargs):
        self.seen.append(list(texts))
        rows = np.array([[len(t), 1.0] for t in texts], dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class ExactStore:
    """A store whose search is exact. `fail_on` names query numbers (counted over
    every search call of one pass) that raise instead of answering."""

    def __init__(self, variants=("a", "b"), fail_on=()) -> None:
        self.name = "exact-store"
        self.variants = tuple(variants)
        self.builds = 0
        self.fail_on = set(fail_on)
        self.vectors = np.zeros((0, 2), dtype=np.float32)
        self.asked = 0

    def fresh(self) -> None:
        pass

    def drop(self) -> None:
        self.vectors = np.zeros((0, 2), dtype=np.float32)

    def build(self, data) -> dict:
        self.builds += 1
        self.vectors = data.vectors
        return {}

    def use_variant(self, variant, probe, k) -> None:
        self.asked = 0

    def search(self, vector, k, variant):
        number, self.asked = self.asked, self.asked + 1
        if number in self.fail_on:
            raise RuntimeError("refused")
        scores = self.vectors @ vector
        return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]

    def info(self) -> dict:
        return {"segments": None}

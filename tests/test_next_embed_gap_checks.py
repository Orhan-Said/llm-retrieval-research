"""The cache check of embed_gap: a variant is compared with its cached vectors only
when a cached file was there before the run, never with a fresh embedding of itself."""

import numpy as np

from lrr.next.embed_gap import checks

TEXTS = ["alpha", "beta", "gamma"]


def fakes(monkeypatch, tmp_path, cached: bool):
    path = tmp_path / "bge-base-0123.npy"
    if cached:
        path.write_bytes(b"")
    embedded: list[tuple[str, bool]] = []

    def embed_cached(texts, name, query, write):
        embedded.append((name, write))
        return np.eye(3, dtype=np.float32), path.name, path.exists()

    monkeypatch.setattr(checks, "cache_file", lambda texts, name, query: path)
    monkeypatch.setattr(checks, "embed_cached", embed_cached)
    return embedded


def test_an_uncached_variant_is_not_checked_and_not_embedded(monkeypatch, tmp_path):
    embedded = fakes(monkeypatch, tmp_path, cached=False)
    row = checks.cache_row("vault-S", "PH", TEXTS, "bge-base", write=False,
                           recheck=lambda *_a: {"min_cosine": 1.0, "n": 3})
    assert embedded == []
    assert (row["check"], row["passed"], row["min_cosine"], row["cache_hit"]) == (
        "cache_recompute", None, None, False)
    assert row["passage_cache"] == "bge-base-0123.npy"


def test_an_uncached_variant_is_written_but_still_not_checked(monkeypatch, tmp_path):
    embedded = fakes(monkeypatch, tmp_path, cached=False)
    row = checks.cache_row("vault-S", "EP", TEXTS, "e5-base", write=True,
                           recheck=lambda *_a: {"min_cosine": 1.0, "n": 3})
    assert embedded == [("e5-base", True)]
    assert (row["passed"], row["min_cosine"]) == (None, None)


def test_a_cached_variant_is_held_against_a_fresh_sample(monkeypatch, tmp_path):
    embedded = fakes(monkeypatch, tmp_path, cached=True)
    seen = []

    def recheck(texts, vectors, name, count, seed):
        seen.append((list(texts), vectors.shape, name, count, seed))
        return {"min_cosine": 0.99995, "n": 3}

    row = checks.cache_row("vault-S", "P0", TEXTS, "bge-base", write=False, recheck=recheck)
    assert embedded == [("bge-base", False)]
    assert seen == [(TEXTS, (3, 3), "bge-base", 200, 20261215)]
    assert (row["passed"], row["min_cosine"], row["chunks"], row["cache_hit"]) == (
        True, 0.99995, 3, True)
    low = checks.cache_row("vault-S", "P0", TEXTS, "bge-base", write=False,
                           recheck=lambda *_a: {"min_cosine": 0.9998, "n": 3})
    assert low["passed"] is False

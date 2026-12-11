import numpy as np

from lrr import embed as embed_module


class FakeEncoder:
    def __init__(self):
        self.batches = []

    def encode(self, texts, **_kwargs):
        self.batches.append(list(texts))
        return np.ones((len(texts), 3))


def test_passage_vectors_are_cached_on_disk_and_queries_get_the_prefix(tmp_path, monkeypatch):
    encoder = FakeEncoder()
    monkeypatch.setattr(embed_module, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(embed_module, "_model", lambda _name: encoder)
    first = embed_module.embed(["a", "b"])
    again = embed_module.embed(["a", "b"])
    assert first.dtype == np.float32 and first.shape == (2, 3)
    assert np.array_equal(first, again)
    assert encoder.batches == [["a", "b"]]  # the second call came from the cache
    embed_module.embed(["a"], query=True, cache=False)
    assert encoder.batches[1] == [
        "Represent this sentence for searching relevant passages: a"]
    assert len(list((tmp_path / "cache").iterdir())) == 1  # cache=False stored nothing
    vectors, seconds = embed_module.timed_embed(["a", "b"])
    assert vectors.shape == (2, 3) and seconds >= 0
    assert len(encoder.batches) == 3  # timing never reads the cache


def test_the_published_embedders_keep_their_pins_and_the_follow_up_ones_are_separate():
    prefix = "Represent this sentence for searching relevant passages: "
    assert embed_module.EMBEDDERS["bge-base"] == (
        "BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a", prefix)
    assert embed_module.EMBEDDERS["bge-small"] == (
        "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", prefix)
    # same weights as bge-base, no instruction on the query
    assert embed_module.EMBEDDERS["bge-base-noinst"][:2] == embed_module.EMBEDDERS["bge-base"][:2]
    assert embed_module.EMBEDDERS["bge-base-noinst"][2] == ""
    assert embed_module.EMBEDDERS["e5-base"] == (
        "intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", "query: ")


def test_a_query_without_an_instruction_is_embedded_as_typed(tmp_path, monkeypatch):
    encoder = FakeEncoder()
    monkeypatch.setattr(embed_module, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(embed_module, "_model", lambda _name: encoder)
    embed_module.embed(["a"], "bge-base-noinst", query=True, cache=False)
    embed_module.embed(["a"], "e5-base", query=True, cache=False)
    assert encoder.batches == [["a"], ["query: a"]]

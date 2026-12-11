"""Variant vectors of the embed_gap follow-up: cache keys that keep variants apart,
the shifted and perturbed query kinds, and the length check."""

import numpy as np
import pytest
from next_embed_gap_toy import FakeEncoder

from lrr import embed as embed_module
from lrr.corpus import Chunk
from lrr.next.embed_gap import vectors


@pytest.fixture
def encoder(tmp_path, monkeypatch):
    fake = FakeEncoder()
    monkeypatch.setattr(embed_module, "_model", lambda _name: fake)
    monkeypatch.setattr(embed_module, "CACHE", tmp_path / "cache")
    return fake


def files(tmp_path):
    return sorted(p.name for p in (tmp_path / "cache").glob("*.npy"))


def test_each_variant_has_its_own_cache_file(encoder, tmp_path):
    embed_module.embed(["q"], "bge-base", query=True)
    embed_module.embed(["q"], "bge-base", query=False)
    embed_module.embed(["Alpha > A\n\nq"], "bge-base")
    assert len(files(tmp_path)) == 3
    noinst = embed_module.embed(["q"], "bge-base-noinst", query=True)
    assert len(files(tmp_path)) == 4
    np.testing.assert_array_equal(noinst, embed_module.embed(["q"], "bge-base", query=False))
    expected = sorted([vectors.cache_file(["q"], "bge-base", True).name,
                       vectors.cache_file(["q"], "bge-base", False).name,
                       vectors.cache_file(["Alpha > A\n\nq"], "bge-base", False).name,
                       vectors.cache_file(["q"], "bge-base-noinst", True).name])
    assert files(tmp_path) == expected


def test_the_cache_is_read_but_written_only_when_asked(encoder, tmp_path):
    first, name, hit = vectors.embed_cached(["abc"], "bge-base", query=False, write=False)
    assert (hit, files(tmp_path)) == (False, [])
    assert name == vectors.cache_file(["abc"], "bge-base", False).name
    np.testing.assert_allclose(first[0], [0.948683, 0.316228], atol=1e-6)
    vectors.embed_cached(["abc"], "bge-base", query=False, write=True)
    assert files(tmp_path) == [name]
    again, _, hit = vectors.embed_cached(["abc"], "bge-base", query=False, write=False)
    assert hit is True
    np.testing.assert_array_equal(again, first)
    assert len(encoder.seen) == 2  # the third call read the file


def test_e5_prefixes_both_sides(encoder):
    chunks = [Chunk("N#0", "N", 0, "body", 1)]
    assert vectors.passage_texts({"N": "body"}, chunks, "EP") == ["passage: body"]
    vectors.query_vectors(["what"], "EQ", write=False)
    assert encoder.seen[-1] == ["query: what"]
    vectors.query_vectors(["what"], "Q0", write=False)
    assert encoder.seen[-1] == ["what"]


def test_centroid_shift_moves_each_query_by_the_others_offset():
    queries = np.array([[1.0, 0.0], [0.6, 0.8]])
    passages = np.array([[0.0, 1.0], [0.0, 1.0]])
    shifted = vectors.centroid_shift(queries, passages)
    np.testing.assert_allclose(shifted[0], [0.894427, 0.447214], atol=1e-6)
    np.testing.assert_array_equal(queries, [[1.0, 0.0], [0.6, 0.8]])
    np.testing.assert_array_equal(passages, [[0.0, 1.0], [0.0, 1.0]])


def test_shift_by_adds_and_renormalises():
    np.testing.assert_allclose(vectors.shift_by(np.array([[1.0, 0.0]]), np.array([0.0, 1.0]))[0],
                               [0.707107, 0.707107], atol=1e-6)


def test_perturb_mixes_in_an_orthogonal_direction():
    source = np.eye(3)[:2]
    mixed = vectors.perturb(source, 1.0, 7)
    np.testing.assert_allclose(np.linalg.norm(mixed, axis=1), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose((mixed * source).sum(axis=1), [0.707107, 0.707107], atol=1e-6)
    half = vectors.perturb(source, 0.5, 7)
    np.testing.assert_allclose((half * source).sum(axis=1), [0.894427, 0.894427], atol=1e-6)
    np.testing.assert_array_equal(vectors.perturb(source, 1.0, 7), mixed)
    np.testing.assert_array_equal(source, np.eye(3)[:2])


def test_check_lengths_refuses_a_text_over_the_limit():
    def words(texts):
        return [len(t.split()) for t in texts]

    with pytest.raises(ValueError, match="3 wordpieces"):
        vectors.check_lengths(["a b c"], limit=2, count=words)
    assert vectors.check_lengths(["a b c", "a"], limit=3, count=words) == 3


def test_phm_vectors_take_the_headed_row_only_after_the_first_chunk():
    plain = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    headed = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    chunks = [Chunk("N#0", "N", 0, "a", 1), Chunk("N#1", "N", 1, "b", 1)]
    np.testing.assert_array_equal(vectors.later_only(chunks, plain, headed),
                                  [[1.0, 0.0], [0.0, 1.0]])

"""What the storage-benchmark runners stamp on every row besides the harness's own
stamps: the hash of the question file the vector and keyword stores are scored on,
and that it is the file they were in fact scored on."""

from types import SimpleNamespace

import numpy as np
import pytest

from lrr.bench import data, harness, run_lexical, run_vectors
from lrr.bench.data import BenchData


def toy() -> BenchData:
    vectors = np.eye(3, dtype=np.float32)
    return BenchData("T", ["a", "b", "c"], ["n0", "n0", "n1"], vectors, ["q?"], vectors[:1],
                     np.zeros(1, dtype=np.float32))


def recording(asked: list[str], questions: list[dict]):
    def load_questions(corpus):
        asked.append(corpus)
        return questions
    return load_questions


def test_every_vault_size_is_asked_the_questions_of_the_smallest_vault(monkeypatch):
    docs: list[str] = []
    asked: list[str] = []
    chunks = [SimpleNamespace(text=f"chunk {i}", doc=f"n{i}") for i in range(12)]
    monkeypatch.setattr(data, "load_documents", lambda corpus: docs.append(corpus) or {})
    monkeypatch.setattr(data, "chunk_documents", lambda _docs, _size, _overlap: chunks)
    monkeypatch.setattr(data, "embed", lambda texts, _embedder, query=False: np.ones(
        (len(texts), 4), dtype=np.float32))
    monkeypatch.setattr(data, "load_questions", recording(asked, [{"question": "q?"}]))
    loaded = data.load("XL")
    assert (docs, asked, loaded.queries, len(loaded.texts)) == (
        ["vault-XL"], ["vault-S"], ["q?"], 12)


@pytest.mark.parametrize("runner", [run_vectors, run_lexical])
def test_a_runner_scores_on_the_question_file_its_rows_name(monkeypatch, runner):
    asked: list[str] = []
    bases: list[dict] = []
    monkeypatch.setattr(runner, "load", lambda _size: toy())
    monkeypatch.setattr(runner, "load_questions", recording(asked, [{"evidence": ["n0"]}]))
    monkeypatch.setattr(runner, "questions_sha", lambda corpus: f"sha of {corpus}",
                        raising=False)
    # No store is made: their constructors open files and connections.
    monkeypatch.setattr(run_vectors, "make_stores", lambda _root, _only: [])
    monkeypatch.setattr(run_lexical, "SqliteFts", lambda _root: None)
    monkeypatch.setattr(run_lexical, "PostgresFts", lambda: None)
    monkeypatch.setattr(harness, "run", lambda _path, base, *_rest, **_kw: bases.append(base))
    args = ("XL", 1, 1, None) if runner is run_vectors else ("XL", 1, 1)
    runner.run(*args)
    assert asked == ["vault-S"]
    assert [b.get("questions_sha") for b in bases] == ["sha of vault-S"]


def test_a_vector_row_names_the_question_file_it_was_scored_on(monkeypatch):
    monkeypatch.setattr(run_vectors, "questions_sha", lambda corpus: f"sha of {corpus}")
    base = run_vectors.base_row("T", toy())
    assert {k: base[k] for k in ("size", "rows", "dim", "queries", "k", "questions_sha")} == {
        "size": "T", "rows": 3, "dim": 3, "queries": 1, "k": 10,
        "questions_sha": "sha of vault-S"}


def test_a_keyword_row_names_the_question_file_it_was_scored_on(monkeypatch):
    monkeypatch.setattr(run_lexical, "questions_sha", lambda corpus: f"sha of {corpus}")
    base = run_lexical.base_row("T", toy())
    assert {k: base[k] for k in ("size", "rows", "queries", "k", "questions_sha")} == {
        "size": "T", "rows": 3, "queries": 1, "k": 30, "questions_sha": "sha of vault-S"}

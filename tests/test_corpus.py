"""Corpus names and question files: a typo or a malformed question must fail loudly."""

import json

import pytest

from lrr import corpus
from lrr.retrieval import index as index_module

KNOWN = "known corpora: vault-S, vault-L, vault-XL, musique"


def test_an_unknown_corpus_name_is_refused_with_the_known_names():
    # 'vault-S musique' came from a shell quoting mistake and once built an empty index.
    with pytest.raises(ValueError, match=f"unknown corpus 'vault-S musique'; {KNOWN}"):
        corpus.load_questions("vault-S musique")
    with pytest.raises(ValueError, match=f"unknown corpus 'vault-S musique'; {KNOWN}"):
        corpus.load_documents("vault-S musique")


def test_building_an_index_for_an_unknown_corpus_fails_before_any_embedding(monkeypatch):
    def no_embedding(*_args, **_kwargs):
        raise AssertionError("embedding must not start for an unknown corpus")

    monkeypatch.setattr(index_module, "embed", no_embedding)
    with pytest.raises(ValueError, match=f"unknown corpus 'vault-Q'; {KNOWN}"):
        index_module.build_index("vault-Q")


def test_a_known_corpus_with_no_documents_on_disk_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="no documents for corpus 'vault-L'"):
        corpus.load_documents("vault-L")


def write_questions(root, rows):
    path = root / "data" / "questions" / "vault.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_a_document_in_two_evidence_groups_of_one_question_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    write_questions(tmp_path, [{"id": "Q1", "evidence": [["a"], ["b"]]},
                               {"id": "Q9", "evidence": [["a", "b"], ["a"]]}])
    with pytest.raises(ValueError, match="Q9: 'a' sits in more than one evidence group"):
        corpus.load_questions("vault-S")


def test_the_question_files_in_the_repository_load():
    assert len(corpus.load_questions("vault-S")) == 180
    assert len(corpus.load_questions("musique")) == 150


def test_the_question_file_hash_is_the_sha256_of_its_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    write_questions(tmp_path, [{"id": "Q1", "evidence": []}])
    # sha256 of the bytes '{"id": "Q1", "evidence": []}\n'
    assert corpus.questions_sha("vault-XL") == (
        "b9eefee7136478e52376a1954afdb05ac3f639705a82d383612f904e5006ee2f")

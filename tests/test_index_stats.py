import numpy as np

from lrr import index_stats
from lrr.run_generation import ARMS
from lrr.store import read_rows


def fake_timed_embed(texts, _name="bge-base"):
    return np.zeros((len(texts), 4), dtype=np.float32), 0.5


def test_every_step_is_measured_for_the_small_vault(tmp_path, monkeypatch):
    monkeypatch.setattr(index_stats, "OUT", tmp_path)
    monkeypatch.setattr(index_stats, "timed_embed", fake_timed_embed)
    path = index_stats.run("vault-S", "bge-base", repeats=2)
    rows = read_rows(path)
    first = {r["step"]: r for r in rows if r["repeat"] == 0}
    assert list(first) == ["read", "chunk", "chunk_small", "embed", "embed_small",
                           "keyword_index", "link_graph", "sql_tables"]
    assert len(rows) == 16
    assert (first["read"]["items"], first["chunk"]["items"]) == (395, 430)
    assert first["chunk_small"]["items"] > 430          # smaller pieces, more of them
    assert first["embed"] == {**first["embed"], "seconds": 0.5, "items": 430,
                              "bytes": 430 * 4 * 4}
    assert first["keyword_index"]["bytes"] > 0
    assert first["link_graph"]["items"] == 1558
    assert first["sql_tables"]["items"] == 395
    assert all(r["seconds"] >= 0 and "load1" in r for r in rows)


def test_every_step_a_method_needs_is_a_step_that_is_measured():
    measured = {"read", "chunk", "chunk_small", "embed", "embed_small", "keyword_index",
                "link_graph", "sql_tables"}
    from lrr.run_retrieval import registry

    known = {*ARMS, *registry("vault-S", "bge-base")}  # answer arms and retrieval methods
    for arm, steps in index_stats.NEEDS.items():
        assert set(steps) <= measured, arm
        assert arm in known, arm
    assert index_stats.NEEDS["bm25"] == ("read", "chunk", "keyword_index")
    assert "embed" not in index_stats.NEEDS["text2sql"]


def test_parent_doc_is_charged_only_for_the_small_chunks_it_searches():
    # make_parent_doc searches the 64-token children's vectors and reads the parent
    # documents' text; it never touches the 256-token vectors or the keyword index (#72).
    assert index_stats.NEEDS["parent_doc"] == ("read", "chunk_small", "embed_small")


def test_every_retrieval_method_has_its_build_steps_listed():
    from lrr.run_retrieval import registry

    for name in registry("vault-S", "bge-base"):
        assert name in index_stats.NEEDS, name
    # the control reranks more candidates from the same index; outlinks use the same graph
    assert index_stats.NEEDS["hybrid_rerank_p80"] == index_stats.NEEDS["hybrid_rerank"]
    assert index_stats.NEEDS["graph_expand_outlinks"] == index_stats.NEEDS["graph_expand"]


def test_every_row_names_the_code_that_measured_it_and_when(tmp_path, monkeypatch):
    monkeypatch.setattr(index_stats, "OUT", tmp_path)
    monkeypatch.setattr(index_stats, "timed_embed", fake_timed_embed)
    monkeypatch.setattr(index_stats, "versions",
                        lambda: {"commit": "abc1234+dirty", "code": "c0de+dirty.1234abcd"})
    monkeypatch.setattr(index_stats, "stamp",
                        lambda: {"at": "2026-12-09T10:00:00+00:00", "load1": 1.5})
    rows = read_rows(index_stats.run("vault-S", "bge-base", repeats=1))
    assert {(r["commit"], r["code"], r["at"], r["load1"]) for r in rows} == {
        ("abc1234+dirty", "c0de+dirty.1234abcd", "2026-12-09T10:00:00+00:00", 1.5)}

"""The index and registry of a vault folder, the row of one pass, the reproduction
row and the runner's gate (lrr.next.same_subject.index, passes, run). No model: the
embedder and reranker are the stand-ins of tests/toy.py and tests/conftest.py."""

import pytest
from toy import fake_embed

from lrr.corpus import ROOT
from lrr.next import common
from lrr.next.same_subject import index as variant
from lrr.next.same_subject import passes, run
from lrr.next.same_subject.settings import BY_LABEL
from lrr.retrieval import index as published_index
from lrr.retrieval import methods
from lrr.run_retrieval import registry

S_ROOT = ROOT / "data" / "vault" / "S"
COMMON = {"at", "child", "chunk", "code", "commit", "complete@1", "complete@10", "complete@3",
          "complete@5", "context_docs", "context_tokens", "corpus", "docs", "embedder", "id",
          "load1", "method", "mrr", "ndcg@1", "ndcg@10", "ndcg@3", "ndcg@5", "questions_sha",
          "recall@1", "recall@10", "recall@3", "recall@5", "seconds", "shown_complete@5",
          "shown_recall@5", "subtype", "type"}
EXTRA = {"hybrid_rerank": {"pool_chunks", "pool_recall", "trace"},
         "hybrid_rerank_p80": {"pool_chunks", "pool_recall", "trace"},
         "graph_expand": {"linked_recall", "pool_chunks", "pool_recall", "seed_recall", "trace"},
         "graph_expand_outlinks": {"linked_recall", "pool_chunks", "pool_recall", "seed_recall",
                                   "trace"},
         "graph_ppr": {"seed_recall", "trace"}}
BASE = {"chunk": [256, 32], "child": [64, 16], "questions_sha": "q", "code": "c",
        "commit": "h", "at": "t", "load1": 1.0}
TOY_QUESTIONS = [
    {"id": "Q0", "type": "factoid", "subtype": "x", "question": "kiwi", "evidence": []},
    {"id": "Q1", "type": "factoid", "subtype": "x", "question": "Which note has mango?",
     "evidence": [["Gamma"]]},
    {"id": "Q2", "type": "link-following", "subtype": "opaque/x", "question": "Alpha kiwi",
     "evidence": [["Alpha"], ["Gamma"]]},
]


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setattr(published_index, "embed", fake_embed)
    monkeypatch.setattr(variant, "embed", fake_embed)
    monkeypatch.setattr(methods, "embed", fake_embed)


def test_folder_index_equals_the_published_index(no_model):
    mine, steps = variant.timed_index("vault-S", S_ROOT)
    theirs = published_index.build_index("vault-S")
    assert len(mine.chunks) == 430
    assert [c.id for c in mine.chunks] == [c.id for c in theirs.chunks]
    assert [c.text for c in mine.chunks] == [c.text for c in theirs.chunks]
    assert mine.by_doc == theirs.by_doc
    assert mine.vault is not None and theirs.vault is not None
    assert mine.vault.backlinks == theirs.vault.backlinks
    assert [s["step"] for s in steps] == ["read", "chunk", "embed", "keyword_index",
                                          "link_graph"]
    assert [s["items"] for s in steps] == [395, 430, 430, 430, 395]


def test_registry_has_the_published_methods_in_order(no_model):
    steps = []
    mine = variant.variant_registry("vault-S", S_ROOT, steps=steps)
    assert list(mine) == list(registry("vault-S", "bge-base"))
    assert list(mine) == list(BY_LABEL["vault-mention-text-XL"].methods)
    mine["parent_doc"]()
    assert [s["step"] for s in steps] == ["chunk_small", "embed_small"]


def test_row_keys_per_method(bench):
    index = bench.index
    makers = {"bm25": methods.bm25, "dense": methods.dense, "hybrid": methods.hybrid,
              "hybrid_rerank": methods.hybrid_rerank,
              "hybrid_rerank_p80": methods.hybrid_rerank_p80,
              "parent_doc": methods.make_parent_doc(index),
              "graph_expand": methods.make_graph_expand(backlinks=True),
              "graph_expand_outlinks": methods.make_graph_expand(backlinks=False),
              "graph_ppr": methods.make_graph_ppr()}
    for name, retrieve in makers.items():
        rows = passes.rows_for(index, name, retrieve, TOY_QUESTIONS, BASE)
        assert [r["id"] for r in rows] == ["Q1", "Q2"]
        assert {key for r in rows for key in r} == COMMON | EXTRA.get(name, set()), name


def test_bm25_row_scores_the_note_it_finds(bench):
    (row,) = passes.rows_for(bench.index, "bm25", methods.bm25, TOY_QUESTIONS[:2], BASE)
    # "mango" is only in Gamma, so BM25 ranks Gamma first and nothing else.
    assert row["docs"] == ["Gamma"]
    assert row["recall@1"] == 1.0
    assert row["mrr"] == 1.0


def test_reproduce_compares_only_the_questions_run(monkeypatch):
    old = [{"id": "A", "docs": ["x"], "code": "p", "commit": "pc"},
           {"id": "B", "docs": ["y"], "code": "p", "commit": "pc"}]
    monkeypatch.setattr(passes, "published", lambda *_: old)
    monkeypatch.setattr(passes, "REPRODUCED", ("docs",))
    same = passes.reproduce("vault-S", "bm25", [{"id": "A", "docs": ["x"]}])
    assert (same["compared"], same["equal"], same["reproduces"], same["limited"]) == (
        1, 1, True, True)
    moved = passes.reproduce("vault-S", "bm25", [{"id": "A", "docs": ["z"]},
                                                  {"id": "B", "docs": ["y"]}])
    assert (moved["equal"], moved["differing"], moved["reproduces"], moved["limited"]) == (
        1, "A", False, False)


def test_pick_takes_ids_or_a_limit():
    questions = [{"id": "U", "evidence": []}, {"id": "A", "evidence": [["x"]]},
                 {"id": "B", "evidence": [["y"]]}]
    assert [q["id"] for q in run.pick(questions, 1, None)] == ["A"]
    assert [q["id"] for q in run.pick(questions, None, ["B"])] == ["B"]
    with pytest.raises(ValueError, match="not answerable question ids: U"):
        run.pick(questions, None, ["U"])


def test_a_variant_waits_for_its_reproduced_bm25(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path)
    trial = BY_LABEL["vault-mention-text-T"]
    with pytest.raises(SystemExit, match="run --only vault-S first"):
        run.gate_passed(trial, "c", 160, dev=False)
    common.write_rows("same_subject", "reproduce/vault-S",
                      [{"method": "bm25", "reproduces": False, "code": "c", "commit": "h"}])
    with pytest.raises(SystemExit):
        run.gate_passed(trial, "c", 160, dev=False)
    common.write_rows("same_subject", "reproduce/vault-S",
                      [{"method": "bm25", "reproduces": True, "questions": 160, "limited": False,
                        "code": "c", "commit": "h"}])
    run.gate_passed(trial, "c", 160, dev=False)
    with pytest.raises(SystemExit):
        run.gate_passed(trial, "other code", 160, dev=False)


def test_stages_name_the_full_run_and_the_trial():
    assert run.STAGES["published"] == ("vault-S", "vault-L", "vault-XL")
    assert len(run.STAGES["primary"]) == 10
    assert run.STAGES["sweep"] == ("vault-mention-text-XL-d25", "vault-mention-text-XL-d50",
                                   "vault-mention-text-XL-dall")
    assert "parent_doc" not in BY_LABEL["vault-mention-text-XL-d25"].methods

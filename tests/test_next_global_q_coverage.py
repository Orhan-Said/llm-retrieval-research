"""Coverage of global-question evidence by top-k retrieval, the spread of evidence over
communities, and the reproduction rows, on the toy bench and hand-made rankings."""

from next_global_q_toy import C1, V1, question

from lrr.next import common
from lrr.next.global_q import coverage
from lrr.retrieval.methods import Retrieved


def test_spread_counts_the_communities_holding_evidence():
    q = question("GT01", "theme", ["x"]) | {"evidence": [["Alpha"], ["Gamma"], ["Beta"]]}
    assert coverage.spread(q, C1) == 2  # Alpha and Gamma share a community
    assert coverage.spread(q | {"evidence": [["Delta"]]}, C1) == 1


def test_ceiling_scope_and_alternative_recall_by_hand():
    assert coverage.ceiling(45, 10) == 10 / 45
    assert coverage.ceiling(2, 10) == 1.0
    ranked = ["A", "B", "C", "D"]
    assert coverage.scope_at(ranked, ["B", "D", "X"], 10) == 2 / 3
    assert coverage.scope_at(ranked, [], 10) is None
    assert coverage.scope_at(ranked, ["A", "B", "C"], 2) == 1.0  # 2 of min(2, 3)
    assert coverage.alt_recall(ranked, ["C", "Y"], 10) == 0.5
    assert coverage.alt_recall(ranked, [], 10) is None


def test_a_coverage_row_scores_the_ranking_against_the_groups(bench):
    q = question("GT01", "theme", ["x"]) | {
        "evidence": [["Beta"], ["Delta"]], "scope_notes": ["Beta", "Gamma"],
        "alt_evidence": [], "scope": "corpus", "family": "gt01"}

    def retrieve(_index, _text):
        return Retrieved(docs=["Beta", "Alpha", "Gamma"], contexts=["b", "a"],
                         context_docs=["Beta", "Alpha"])

    row = coverage.coverage_row(bench.index, "fake", retrieve, q, C1)
    assert row["recall@1"] == 0.5
    assert row["recall@10"] == 0.5
    assert row["complete@5"] == 0.0
    assert row["mrr"] == 1.0
    assert row["ceiling@10"] == 1.0
    assert row["scope@10"] == 1.0
    assert row["shown_recall@5"] == 0.5
    assert row["spread_c1"] == 2
    assert row["groups"] == 2
    assert row["alt_recall@10"] is None


def test_reproduction_compares_reruns_with_the_published_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    published = [{"id": "q1", "docs": ["A"], "mrr": 1.0, "recall@5": 1.0, "recall@10": 1.0,
                  "complete@5": 1.0, "ndcg@10": 1.0, **V1},
                 {"id": "q2", "docs": ["B"], "mrr": 0.5, "recall@5": 1.0, "recall@10": 1.0,
                  "complete@5": 1.0, "ndcg@10": 0.6, **V1}]
    rerun = [published[0], published[1] | {"mrr": 0.25}]
    row = coverage.reproduce_method("bm25", published, rerun)
    assert (row["method"], row["compared"], row["equal"], row["differing"]) == (
        "bm25", 2, 1, "q2")
    assert row["max_abs_diff"] == 0.25
    assert row["reproduces"] is False


def test_each_method_keeps_its_own_reproduction_file(bench, tmp_path, monkeypatch):
    """A rerun of one method at a later code version must not meet the other methods'
    rows of the earlier version in one file, which `write_rows` refuses."""
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw")
    q = question("GT01", "kiwi", ["x"]) | {"evidence": [["Beta"]], "scope_notes": ["Beta"]}

    def retrieve(_index, _text):
        return Retrieved(docs=["Beta", "Alpha"], contexts=["b"], context_docs=["Beta"])

    old = [{"id": "p1", "docs": ["Beta", "Alpha"], "mrr": 1.0, "recall@5": 1.0,
            "recall@10": 1.0, "complete@5": 1.0, "ndcg@10": 1.0, **V1}]
    monkeypatch.setattr(coverage, "build_index", lambda *args: bench.index)
    monkeypatch.setattr(coverage.questions, "load", lambda corpus: [q])
    monkeypatch.setattr(coverage.communities, "load", lambda corpus, level: C1)
    monkeypatch.setattr(coverage, "load_questions",
                        lambda corpus: [{"id": "p1", "question": "kiwi", "evidence": [["Beta"]]}])
    monkeypatch.setattr(coverage, "registry",
                        lambda corpus, embedder: {"bm25": lambda: retrieve,
                                                  "dense": lambda: retrieve})
    monkeypatch.setattr(coverage, "published", lambda corpus, method: old)
    monkeypatch.setattr(coverage, "published_sha", lambda corpus: "sha")
    monkeypatch.setattr(coverage, "run_base", lambda **settings: dict(V1))
    coverage.run_corpus("toy", ["bm25", "dense"], 0)
    later = {"code": "bbbb222222", "commit": "def5678"}
    monkeypatch.setattr(coverage, "run_base", lambda **settings: dict(later))
    coverage.run_corpus("toy", ["dense"], 0)
    first = common.read_rows("global_q", "reproduce__toy__bm25")
    second = common.read_rows("global_q", "reproduce__toy__dense")
    assert [(r["method"], r["code"], r["reproduces"]) for r in first] == [
        ("bm25", "aaaa111111", True)]
    assert [(r["method"], r["code"]) for r in second] == [("dense", "bbbb222222")]

"""The check rows of the link_rank runner (lrr.next.link_rank.checks), on hand-made
rows whose outcome is worked out by hand."""

from next_link_rank_toy import V1

from lrr.next.link_rank import checks


def rows(*pairs):
    return [{"id": qid, "corpus": "vault-S", **fields, **V1} for qid, fields in pairs]


def test_the_pool_must_equal_graph_expands():
    same = {"pool": ["A", "B"], "candidates": 2, "chunks": ["A#0", "B#0"]}
    mine = rows(("Q1", {"method": "link_context", "trace": same}),
                ("Q2", {"method": "link_context", "trace": same}))
    reference = rows(("Q1", {"trace": same}),
                     ("Q2", {"trace": {**same, "chunks": ["B#0", "A#0"]}}))
    found = checks.same_pool(mine, reference)
    assert (found["check"], found["method"], found["n"], found["passed"]) == (
        "same_pool", "link_context", 2, 1)
    assert found["differing"] == "Q2"


def test_beta_zero_must_give_the_plain_order():
    trace = {"chunk_docs": ["A", "B", "C"], "logits": [1.0, 3.0, 2.0], "top_links": {}}
    mine = rows(("Q1", {"method": "link_bonus", "trace": trace}),
                ("Q2", {"method": "link_bonus", "trace": trace}))
    reference = rows(("Q1", {"docs": ["B", "C", "A"]}), ("Q2", {"docs": ["A", "B", "C"]}))
    found = checks.beta0(mine, reference)
    assert (found["check"], found["n"], found["passed"], found["differing"]) == (
        "beta0", 2, 1, "Q2")


def test_the_offline_order_must_equal_the_online_one():
    trace = {"chunk_docs": ["A", "B", "C"], "logits": [3.0, 2.0, 1.0],
             "top_links": {"A": ["C"]}}
    mine = rows(("Q1", {"method": "link_bonus", "docs": ["A", "B", "C"], "trace": trace}),
                ("Q2", {"method": "link_bonus", "docs": ["A", "C", "B"], "trace": trace}))
    found = checks.offline_equals_online(mine, 1, 1.0)
    assert (found["n"], found["passed"], found["differing"]) == (2, 1, "Q2")


def test_seed_chunk_logits_drift_is_the_largest_gap_on_seed_chunks():
    context = rows(("Q1", {"method": "link_context", "trace": {
        "seeds": ["A"], "chunk_docs": ["A", "A", "B"], "logits": [1.0, 2.0, 0.5]}}))
    plain = rows(("Q1", {"method": "link_bonus", "trace": {
        "seeds": ["A"], "chunk_docs": ["A", "A", "B"], "logits": [1.0, 2.25, 0.0]}}))
    found = checks.seed_logit_drift(context, plain)
    assert (found["n"], found["passed"], found["value"]) == (1, 0, 0.25)


def test_counts_of_truncation_ties_caps_and_missing_sentences():
    mine = rows(("Q1", {"method": "link_context", "reranker_truncated": 2, "trace": {
                    "logits": [1.0, 1.0, 0.0], "capped": ["X"], "no_sentence": []}}),
                ("Q2", {"method": "link_context", "reranker_truncated": 0, "trace": {
                    "logits": [2.0, 1.0], "capped": [], "no_sentence": ["Y", "Z"]}}))
    found = {row["check"]: (row["n"], row["value"]) for row in checks.counts(mine)}
    assert found == {"truncated": (2, 2), "ties_top10": (2, 1), "capped": (2, 1),
                     "no_sentence": (2, 2)}


def test_the_reproduction_row_compares_docs_and_scores():
    published = [{"id": "Q1", "docs": ["A"], "recall@5": 1.0, "code": "old", "commit": "c0"},
                 {"id": "Q2", "docs": ["B"], "recall@5": 0.0, "code": "old", "commit": "c0"}]
    rerun = rows(("Q1", {"method": "graph_expand", "docs": ["A"], "recall@5": 1.0}),
                 ("Q2", {"method": "graph_expand", "docs": ["C"], "recall@5": 0.0}))
    found = checks.reproduction("vault-S", "graph_expand", published, rerun, ("docs",
                                                                              "recall@5"))
    assert (found["check"], found["n"], found["passed"], found["differing"]) == (
        "reproduction", 2, 1, "Q2")
    assert found["published_code"] == "old"


def test_latency_correctness_needs_the_same_code():
    disk = rows(("Q1", {"method": "graph_expand", "docs": ["A", "B"]}))
    same = checks.latency_correct("vault-S", "graph_expand", {"Q1": ["A", "B"]}, disk,
                                  V1["code"])
    assert (same["n"], same["passed"], same["comparable"]) == (1, 1, True)
    other = checks.latency_correct("vault-S", "graph_expand", {"Q1": ["A", "B"]}, disk,
                                   "zzzz999999")
    assert (other["n"], other["passed"], other["comparable"]) == (1, 0, False)

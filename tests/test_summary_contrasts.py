"""Whether the lead of one method over another changed between two conditions, paired
over the same questions: a contrast of four files."""

import csv

import pytest

from lrr import summary, summary_contrasts
from lrr.store import append_row

KINDS = ["factoid", "factoid", "multi-hop", "multi-hop"]
PAIR = ((("big", "fake"), ("small", "fake")),)


def rows(recalls, corpus="small", code="c0de", commit="abc1234", **extra):
    return [{"id": f"Q{i}", "corpus": corpus, "type": kind, "subtype": "plain",
             "seconds": 0.001, "context_tokens": 100, "recall@5": value,
             "complete@5": float(value == 1.0), "recall@10": value, "mrr": value,
             "ndcg@10": value, "shown_recall@5": value, "shown_complete@5": 0.0,
             "chunk": [256, 32], "child": [64, 16], "questions_sha": "abc",
             "code": code, "commit": commit, **extra}
            for i, (value, kind) in enumerate(zip(recalls, KINDS, strict=True))]


# bm25 leads dense by [0, 0.5, 0, 0.5] on the small vault (mean 0.25) and by
# [0, 1, 0.5, 0.5] on the big one (mean 0.5): the lead grows by [0, 0.5, 0.5, 0].
SMALL = {"dense": [1.0, 0.0, 0.5, 0.5], "bm25": [1.0, 0.5, 0.5, 1.0]}
BIG = {"dense": [1.0, 0.0, 0.0, 0.5], "bm25": [1.0, 1.0, 0.5, 1.0]}


def runs_of(big=BIG, small=SMALL):
    return ({("big", "fake", method): rows(values, "big") for method, values in big.items()}
            | {("small", "fake", method): rows(values) for method, values in small.items()})


def test_a_contrast_is_the_change_in_one_methods_lead_over_another():
    table = summary_contrasts.contrast_pairs(runs_of(), PAIR)
    whole = next(r for r in table if (r["questions"], r["metric"]) == ("all", "recall@5"))
    # The growth [0, 0.5, 0.5, 0] has mean 0.25. A resample of four questions takes only
    # the two zeros with chance 1/16 and only the two halves with chance 1/16, both
    # above 2.5%, so the interval is [0, 0.5]. p: 587 draws take only the zeros (the
    # same draws as for graph_expand in test_summary, whose zeros sit at the same
    # places), so p = 2 * 588 / 10,001.
    assert whole == {"method": "bm25", "baseline": "dense", "corpus": "big",
                     "embedder": "fake", "base_corpus": "small", "base_embedder": "fake",
                     "questions": "all", "n": 4, "metric": "recall@5", "diff": 0.25,
                     "low": 0.0, "high": 0.5, "p": 0.117588, "differing": 2, "code": "c0de",
                     "commit": "abc1234"}
    assert list(whole) == ["method", "baseline", "corpus", "embedder", "base_corpus",
                           "base_embedder", "questions", "n", "metric", "diff", "low", "high",
                           "p", "differing", "code", "commit"]
    # factoid: leads [0, 1] against [0, 0.5]; multi-hop: [0.5, 0.5] against [0, 0.5]
    factoid = next(r for r in table if (r["questions"], r["metric"]) == ("factoid", "recall@5"))
    hops = next(r for r in table if (r["questions"], r["metric"]) == ("multi-hop", "recall@5"))
    assert (factoid["n"], factoid["diff"], factoid["differing"]) == (2, 0.25, 1)
    assert (hops["n"], hops["diff"], hops["differing"]) == (2, 0.25, 1)
    # complete@5 (a score of 1 only): leads [0, 1, 0, 1] against [0, 0, 0, 1]
    complete = next(r for r in table if (r["questions"], r["metric"]) == ("all", "complete@5"))
    assert (complete["diff"], complete["differing"]) == (0.25, 1)
    assert {r["metric"] for r in table} == set(summary.PAIR_METRICS)
    assert len(table) == 3 * len(summary.PAIR_METRICS)


def test_a_lead_that_is_the_same_under_both_conditions_differs_nowhere():
    same = {"dense": [1.0, 0.0, 0.5, 0.5], "bm25": [1.0, 0.5, 0.5, 1.0]}
    table = summary_contrasts.contrast_pairs(runs_of(big=same), PAIR)
    whole = next(r for r in table if (r["questions"], r["metric"]) == ("all", "recall@5"))
    assert (whole["diff"], whole["low"], whole["high"], whole["differing"]) == (
        0.0, 0.0, 0.0, 0)


def test_a_pair_or_condition_without_files_is_skipped():
    # hybrid has no file on the small vault, so neither hybrid against dense nor
    # hybrid against bm25 is contrasted
    runs = runs_of() | {("big", "fake", "hybrid"): rows([1.0, 1.0, 1.0, 1.0], "big")}
    table = summary_contrasts.contrast_pairs(runs, PAIR)
    assert {(r["method"], r["baseline"]) for r in table} == {("bm25", "dense")}
    elsewhere = ((("big", "fake"), ("other", "fake")),)
    assert summary_contrasts.contrast_pairs(runs, elsewhere) == []
    only_dense = {key: rs for key, rs in runs.items() if key[2] == "dense"}
    assert summary_contrasts.contrast_pairs(only_dense, PAIR) == []


def test_four_files_that_do_not_hold_the_same_questions_are_refused():
    runs = runs_of()
    runs["big", "fake", "bm25"] = [{**r, "id": f"X{i}"} for i, r in enumerate(runs["big", "fake",
                                                                                   "bm25"])]
    with pytest.raises(ValueError) as error:
        summary_contrasts.contrast_pairs(runs, PAIR)
    assert str(error.value) == (
        "big__bm25__fake.jsonl, big__dense__fake.jsonl, small__bm25__fake.jsonl, "
        "small__dense__fake.jsonl: not the same questions in the same order, so the lead of "
        "bm25 over dense cannot be paired")


def test_a_method_measured_by_other_code_under_the_other_condition_is_refused():
    runs = runs_of()
    runs["big", "fake", "dense"] = rows(BIG["dense"], "big", code="0ther")
    with pytest.raises(ValueError) as error:
        summary_contrasts.contrast_pairs(runs, PAIR)
    assert str(error.value) == (
        "big fake and small fake dense: the files disagree on code (0ther, c0de), so a "
        "difference between them could come from the code; rerun lrr.run_retrieval for "
        "one of them")


def test_the_contrasts_are_the_conditions_and_the_two_large_vaults():
    assert summary_contrasts.CONTRASTS == (
        *summary.CONDITIONS, (("vault-XL", "bge-base"), ("vault-L", "bge-base")))
    assert (("vault-XL", "bge-base"), ("vault-L", "bge-base")) not in summary.CONDITIONS


def test_the_contrasts_table_is_written_beside_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    monkeypatch.setattr("lrr.summary_checks.known_methods",
                        lambda corpus, embedder: {"dense", "bm25"})
    names = {"big": "vault-XL", "small": "vault-L"}
    for (corpus, _, method), run in runs_of().items():
        name = names[corpus]
        for row in run:
            append_row(tmp_path / "raw" / "retrieval" / f"{name}__{method}__bge-base.jsonl",
                       {**row, "corpus": name})
    summary.main()
    with (tmp_path / "summary" / "retrieval_contrasts.csv").open(newline="") as f:
        table = list(csv.DictReader(f))
    assert list(table[0]) == ["method", "baseline", "corpus", "embedder", "base_corpus",
                              "base_embedder", "questions", "n", "metric", "diff", "low",
                              "high", "p", "differing", "code", "commit"]
    first = next(r for r in table if (r["questions"], r["metric"]) == ("all", "recall@5"))
    assert (first["corpus"], first["base_corpus"], first["diff"], first["differing"]) == (
        "vault-XL", "vault-L", "0.25", "2")

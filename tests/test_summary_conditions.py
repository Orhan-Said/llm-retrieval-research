"""The same method under two conditions, on the same questions: a larger vault
against the small one, a smaller embedding model against the larger."""

import csv

import pytest

from lrr import summary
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


SMALL = [1.0, 0.0, 0.5, 0.5]
BIG = [1.0, 0.0, 0.0, 0.5]


def runs_of(big=None, small=None):
    return {("big", "fake", "dense"): big or rows(BIG, "big"),
            ("small", "fake", "dense"): small or rows(SMALL)}


def test_a_method_is_compared_with_itself_under_the_other_condition():
    table = summary.condition_pairs(runs_of(), PAIR)
    whole = next(r for r in table if (r["questions"], r["metric"]) == ("all", "recall@5"))
    assert whole == {"method": "dense", "corpus": "big", "embedder": "fake",
                     "base_corpus": "small", "base_embedder": "fake", "questions": "all",
                     "n": 4, "metric": "recall@5", "diff": -0.125, "low": -0.375, "high": 0.0,
                     "p": whole["p"], "differing": 1, "ahead": 0, "behind": 1,
                     "code": "c0de", "commit": "abc1234"}
    assert 0 < whole["p"] <= 1
    hops = next(r for r in table if (r["questions"], r["metric"]) == ("multi-hop", "recall@5"))
    assert (hops["n"], hops["diff"], hops["differing"], hops["ahead"], hops["behind"]) == (
        2, -0.25, 1, 0, 1)
    assert {r["questions"] for r in table} == {"all", "factoid", "multi-hop"}


def test_a_method_that_ran_under_one_condition_only_is_left_out():
    runs = runs_of() | {("big", "fake", "graph_expand"): rows(BIG, "big")}
    assert {r["method"] for r in summary.condition_pairs(runs, PAIR)} == {"dense"}
    assert summary.condition_pairs({("small", "fake", "dense"): rows(SMALL)}, PAIR) == []


def test_two_conditions_measured_by_different_code_are_not_compared():
    runs = runs_of(big=rows(BIG, "big", code="0ther"))
    with pytest.raises(ValueError) as error:
        summary.condition_pairs(runs, PAIR)
    assert str(error.value) == (
        "big fake and small fake dense: the files disagree on code (0ther, c0de), so a "
        "difference between them could come from the code; rerun lrr.run_retrieval for "
        "one of them")


def test_two_conditions_with_other_chunking_are_not_compared():
    runs = runs_of(big=rows(BIG, "big", chunk=[128, 16]))
    with pytest.raises(ValueError) as error:
        summary.condition_pairs(runs, PAIR)
    assert str(error.value).startswith("big fake and small fake dense: the files disagree on "
                                       "chunk ([128, 16], [256, 32])")


def test_two_conditions_asked_different_questions_are_not_compared():
    other = [{**r, "id": f"X{i}"} for i, r in enumerate(rows(BIG, "big"))]
    with pytest.raises(ValueError, match="big dense: not the same questions as small fake"):
        summary.condition_pairs(runs_of(big=other), PAIR)


def test_the_real_conditions_are_vault_sizes_and_the_smaller_embedder():
    assert summary.CONDITIONS == (
        (("vault-L", "bge-base"), ("vault-S", "bge-base")),
        (("vault-XL", "bge-base"), ("vault-S", "bge-base")),
        (("vault-S", "bge-small"), ("vault-S", "bge-base")),
        (("musique", "bge-small"), ("musique", "bge-base")))


def test_the_table_is_written_beside_the_others(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(summary, "RAW", tmp_path / "raw")
    monkeypatch.setattr(summary, "OUT", tmp_path / "summary")
    monkeypatch.setattr(summary, "CONDITIONS", PAIR)
    monkeypatch.setattr("lrr.summary_checks.known_methods", lambda corpus, embedder: {"dense"})
    for (corpus, embedder, method), run in runs_of().items():
        for row in run:
            append_row(tmp_path / "raw" / "retrieval" / f"{corpus}__{method}__{embedder}.jsonl",
                       row)
    summary.main()
    with (tmp_path / "summary" / "retrieval_conditions.csv").open(newline="") as f:
        table = list(csv.DictReader(f))
    assert list(table[0]) == ["method", "corpus", "embedder", "base_corpus", "base_embedder",
                              "questions", "n", "metric", "diff", "low", "high", "p",
                              "differing", "ahead", "behind", "code", "commit"]
    first = next(r for r in table if (r["questions"], r["metric"]) == ("all", "recall@5"))
    assert (first["corpus"], first["base_corpus"], first["diff"]) == ("big", "small", "-0.125")

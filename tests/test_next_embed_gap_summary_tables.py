"""The summary of embed_gap as a whole: the two pre-named families put together from
retrieval and probe rows with their Holm-adjusted p, and the preconditions the summary
refuses on (the checks, and one code version over every raw file).

Expected p values, worked out by hand. A constant per-question difference puts every
bootstrap draw on one side of 0, so p = 2 / 10001; a zero difference puts every draw on
0, so p = 1. Two builds of each passage variant with separated means give a build
permutation p of 2 / 6. Holm over (2/10001, 1, 2/10001, 1/3) gives (8/10001, 1,
8/10001, 2/3); over (1, 2/10001, 2/10001) it gives (1, 6/10001, 6/10001)."""

import pytest

from lrr.next.embed_gap import summary

V = {"code": "k1", "commit": "c0ffee1"}
GRID = ("held-out~0.5", "held-out~0.75", "held-out~1.0", "held-out~1.5")
CHECKS = [{"check": "lengths", "corpus": "vault-S", "variant": "PH", "passed": True, **V},
          {"check": "services", "corpus": "", "variant": "", "passed": False,
           "enforced": False, **V},
          {"check": "cache_recompute", "corpus": "vault-S", "variant": "EP", "passed": None,
           **V}]


def ret(cell, qid, recall):
    return {"corpus": "vault-XL", "cell": cell, "method": "dense", "id": qid,
            "type": "factoid", "subtype": "x", "recall@5": recall, "ndcg@10": recall,
            "mrr": recall, "shown_recall@5": recall, "context_tokens": 100, **V}


def probe(kind, passage, build, value, n):
    return {"corpus": "vault-XL", "store": "pgvector-hnsw", "variant": "ef40",
            "passage_variant": passage, "queries": kind, "query_variant": None,
            "perturb": None, "build": build, "per_query": [value] * n, "errors": 0,
            "segments": None, "plan": ["Index Scan using gap_pgvector_hnsw_hnsw"],
            "held_out_hash": "h", "in_index_hash": "i", "indexed_rows": 34220, **V}


def geo(kind, qid):
    return {"corpus": "vault-XL", "passage_variant": "P0", "queries": kind,
            "query_variant": None, "perturb": None, "query_id": qid, "position": 0,
            "twin": False, "top1_sim": 0.9, "kth_sim": 0.8, "rc10": 1.2, "lid100": 10.0,
            "lid20": 8.0, "lid50": 9.0, "zero_distances": 0, **V}


def raw_rows():
    retrieval = [ret("QI-P0", q, 0.0) for q in ("Q1", "Q2")]
    retrieval += [ret("Q0-P0", q, 0.5) for q in ("Q1", "Q2")]
    retrieval += [ret("QI-PH", q, 0.0) for q in ("Q1", "Q2")]
    rows = []
    for build in (0, 1):
        rows += [probe("questions/QI", "P0", build, 0.5, 2),
                 probe("questions/Q0", "P0", build, 0.9, 2),
                 probe("questions/QS", "P0", build, 0.5, 2),
                 probe("questions/QI", "PH", build, 0.8 + 0.1 * build, 2),
                 probe("held-out", "P0", build, 1.0, 60),
                 probe("held-out+offset", "P0", build, 0.25, 60),
                 *(probe(kind, "P0", build, 0.5, 60) for kind in GRID)]
    geometry = [geo(kind, i) for kind in (*GRID, "held-out+offset") for i in range(60)]
    return retrieval, rows, geometry


def holm_of(tables):
    pairs = [*tables["retrieval_pairs"], *tables["probe_pairs"]]
    return {(r.get("comparison") or r["cell"], r["family"]): r["p_holm"] for r in pairs
            if r["family"] in ("primary", "mechanism")}


def test_both_families_are_put_together_and_adjusted():
    retrieval, rows, geometry = raw_rows()
    tables = summary.build_tables(retrieval, [], rows, geometry, [], CHECKS, [])
    assert holm_of(tables) == pytest.approx({
        ("Q0-P0", "primary"): 8 / 10001, ("QI-PH", "primary"): 1.0,
        ("Q0 vs QI", "primary"): 8 / 10001, ("PH vs P0, questions/QI", "primary"): 2 / 3,
        ("QS vs QI", "mechanism"): 1.0, ("HP1.0 vs H", "mechanism"): 6 / 10001,
        ("HO vs HP, matched", "mechanism"): 6 / 10001})
    matched = next(r for r in tables["probe_pairs"] if r["comparison"] == "HO vs HP, matched")
    assert (matched["n"], matched["testable"], matched["direction"]) == (60, True, "lower")
    assert matched["diff"] == pytest.approx(-0.25)
    assert all(r["code"] == "k1" for found in tables.values() for r in found)


def test_the_summary_refuses_without_checks_or_after_a_failed_one():
    retrieval, rows, geometry = raw_rows()
    with pytest.raises(ValueError, match="no checks rows"):
        summary.build_tables(retrieval, [], rows, geometry, [], [], [])
    failed = [*CHECKS, {"check": "boundaries", "corpus": "vault-XL", "variant": "PH",
                        "passed": False, **V}]
    with pytest.raises(ValueError, match="failed checks: boundaries vault-XL PH"):
        summary.build_tables(retrieval, [], rows, geometry, [], failed, [])


def test_the_summary_refuses_rows_of_two_code_versions_in_any_file():
    retrieval, rows, geometry = raw_rows()
    costs = [{"size": "XL", "passage_variant": "P0", "texts": 2, "wordpiece_tokens": 3,
              "error": None, "encode_s": 1.0, "tokenize_s": 0.1, "load1": 1.0,
              "min_cosine_vs_cache": 1.0, "code": "k2", "commit": "c2"}]
    with pytest.raises(ValueError, match="more than one code version"):
        summary.build_tables(retrieval, [], rows, geometry, costs, CHECKS, [])
    other_checks = [{**row, "code": "k2", "commit": "c2"} for row in CHECKS]
    with pytest.raises(ValueError, match="more than one code version"):
        summary.build_tables(retrieval, [], rows, geometry, [], other_checks, [])

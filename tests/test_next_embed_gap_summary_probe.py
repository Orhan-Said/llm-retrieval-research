"""Probe pairs, geometry medians, templates and probe reproduction of embed_gap, from
hand-made rows whose expected values were worked out by hand."""

import pytest

from lrr.next.embed_gap import summary, summary_geometry, summary_probe

V = {"code": "k1", "commit": "c0ffee1"}


def row(kind, passage, build, per_query, corpus="vault-XL", store="pgvector-hnsw",
        setting="ef40", **extra):
    return {"corpus": corpus, "store": store, "variant": setting, "passage_variant": passage,
            "queries": kind, "build": build, "per_query": per_query, "errors": 0,
            "plan": ["->  Index Scan using x"], "held_out_hash": "h", "in_index_hash": "i",
            "indexed_rows": 34220, **extra, **V}


def test_same_build_pairs_and_the_primary_family():
    rows = [row("questions/Q0", "P0", 0, [1.0, 0.8]), row("questions/Q0", "P0", 1, [1.0, 0.9]),
            row("questions/QI", "P0", 0, [0.5, 0.5]), row("questions/QI", "P0", 1, [0.5, 0.5])]
    found = summary_probe.probe_pairs(rows, {})
    assert len(found) == 1
    got = found[0]
    assert (got["comparison"], got["design"], got["family"]) == ("Q0 vs QI", "same_builds",
                                                                 "primary")
    assert got["diff"] == pytest.approx(0.425)  # (0.9 + 0.95) / 2 - 0.5
    assert (got["build_diff_min"], got["build_diff_max"]) == (pytest.approx(0.4),
                                                              pytest.approx(0.45))
    # Every draw of builds and queries keeps Q0 at least 0.3 ahead.
    assert got["low"] >= 0.3 and got["direction"] == "higher"
    assert got["p"] == pytest.approx(2 / 10001)
    other = summary_probe.probe_pairs([{**r, "variant": "ef200"} for r in rows], {})
    assert other[0]["family"] == "exploratory"


def test_headed_against_plain_passages_on_different_builds():
    rows = [row("questions/QI", "P0", 0, [0.5, 0.5]), row("questions/QI", "P0", 1, [0.6, 0.6]),
            row("questions/QI", "PH", 0, [0.8, 0.8]), row("questions/QI", "PH", 1, [0.9, 0.9])]
    got = summary_probe.probe_pairs(rows, {})[0]
    assert (got["comparison"], got["design"]) == ("PH vs P0, questions/QI", "different_builds")
    assert got["diff"] == pytest.approx(0.3)
    # 2 of the 6 ways to split four build means two and two are as far apart.
    assert got["p"] == pytest.approx(1 / 3)
    assert got["separated"] is True
    assert (got["build_diff_min"], got["build_diff_max"]) == (pytest.approx(0.2),
                                                              pytest.approx(0.4))


def test_a_matched_comparison_with_too_few_pairs_is_not_testable():
    grid = ("held-out~0.5", "held-out~0.75", "held-out~1.0", "held-out~1.5")
    rows = [row(k, "P0", 0, [0.5]) for k in (*grid, "questions/QI")]
    rc = {("vault-XL", "P0", k): [1.2] for k in grid} | {("vault-XL", "P0", "questions/QI"): [1.21]}
    found = [r for r in summary_probe.probe_pairs(rows, rc) if r["design"] == "matched"]
    assert [(r["comparison"], r["n"], r["testable"]) for r in found] == [
        ("QI vs HP, matched", 1, False)]
    assert "diff" not in found[0]


def test_holm_needs_the_whole_family():
    rows = [{"family": "primary", "p": 0.01}, {"family": "mechanism", "p": 0.02}]
    got = summary.adjust_families(rows, summary.FAMILY_SIZES)
    assert [r["p_holm"] for r in got] == [None, None]


def geo(kind, qid, rc10, position=None, twin=None, corpus="vault-L"):
    return {"corpus": corpus, "passage_variant": "P0", "queries": kind, "query_variant": None,
            "perturb": None, "query_id": qid, "position": position, "twin": twin,
            "top1_sim": 0.9, "kth_sim": 0.8, "rc10": rc10, "lid100": 10.0, "lid20": 8.0,
            "lid50": 9.0, "zero_distances": 0}


def test_geometry_medians_split_by_position_and_twin():
    rows = [geo("held-out", 1, 1.2, 0, True), geo("held-out", 2, 1.4, 1, False),
            geo("held-out", 3, 1.6, 0, False),
            {"corpus": "vault-L", "passage_variant": "P0", "queries": "held-out",
             "kind_row": True, "n": 3, "centroid_cos": 0.99, "centroid_gap": 0.04}]
    table = {(r["position_group"], r["twin"]): r for r in summary_geometry.geometry_table(rows)}
    assert table[("all", "all")]["rc10"] == 1.4 and table[("all", "all")]["n"] == 3
    assert table[("first", "all")]["rc10"] == pytest.approx(1.4)
    assert table[("later", "all")]["rc10"] == 1.4
    assert table[("all", "yes")]["n"] == 1 and table[("all", "no")]["rc10"] == 1.5
    assert table[("all", "all")]["centroid_cos"] == 0.99
    assert summary_geometry.twin_flags(rows) == {("vault-L", "P0", "held-out"): [True, False,
                                                                                 False]}


def test_templates_compare_the_two_gaps():
    rows = [row("held-out", "P0", 0, [0.9, 0.9], corpus="vault-L"),
            row("questions/QI", "P0", 0, [0.6, 0.6], corpus="vault-L"),
            row("held-out", "P0", 0, [0.8, 0.8], corpus="musique"),
            row("questions/QI", "P0", 0, [0.7, 0.7], corpus="musique")]
    geometry = [geo("held-out", 1, 1.6), geo("questions/QI", "Q1", 1.2)]
    table = {r["corpus"]: r for r in summary_geometry.templates_table(rows, geometry)}
    assert table["vault-L"]["gap"] == pytest.approx(0.3)
    assert table["vault-L"]["rc10_gap"] == pytest.approx(0.4)
    assert table["vault-L"]["plan_is_index"] is True
    assert table["vault-L minus musique"]["diff"] == pytest.approx(0.2)


def test_probe_reproduction_against_the_published_range():
    rows = [row("held-out", "P0", 0, [1.0, 0.9]), row("held-out", "P0", 1, [0.9, 0.9])]
    published = [{"store": "pgvector-hnsw", "variant": "ef40", "queries": "held-out chunks",
                  "recall@10": value, "held_out_hash": "h", "in_index_hash": "x",
                  "indexed_rows": 34220, "code": "b567c34b13"} for value in (0.93, 0.96)]
    got = summary_geometry.probe_reproduce(rows, published)[0]
    assert got["mean"] == pytest.approx(0.925)
    assert (got["low_build"], got["high_build"]) == (pytest.approx(0.9), pytest.approx(0.95))
    assert got["within_published_range"] is False
    assert (got["held_out_hash_equal"], got["in_index_hash_equal"]) == (True, False)


def test_a_matched_comparison_uses_only_the_pool_queries_it_matched():
    """Sixty offset queries at rc10 1.2 find their partners among the sixty pool
    queries of a = 0.5 at the same contrast; the rest of the pool sits at 2.0, outside
    the tolerance. So the difference is 0.25 - 1.0 on every pair and every draw."""
    grid = ("held-out~0.5", "held-out~0.75", "held-out~1.0", "held-out~1.5")
    recall = {"held-out~0.5": 1.0, "held-out~0.75": 0.0, "held-out~1.0": 0.0,
              "held-out~1.5": 0.0, "held-out+offset": 0.25}
    rows = [row(k, "P0", b, [value] * 60) for k, value in recall.items() for b in (0, 1)]
    rc = {("vault-XL", "P0", k): [2.0] * 60 for k in grid[1:]}
    rc |= {("vault-XL", "P0", k): [1.2] * 60 for k in ("held-out~0.5", "held-out+offset")}
    got = next(r for r in summary_probe.probe_pairs(rows, rc)
               if r["comparison"] == "HO vs HP, matched")
    assert (got["n"], got["testable"], got["family"], got["design"]) == (
        60, True, "mechanism", "matched")
    assert (got["diff"], got["low"], got["high"]) == (pytest.approx(-0.75),
                                                      pytest.approx(-0.75),
                                                      pytest.approx(-0.75))
    assert got["p"] == pytest.approx(2 / 10001) and got["direction"] == "lower"
    assert got["plan_is_index"] is True


def test_a_sequential_scan_leaves_the_comparison_without_a_verdict():
    rows = [row("questions/Q0", "P0", 0, [1.0, 0.8]), row("questions/QI", "P0", 0, [0.5, 0.5])]
    scanned = [{**r, "plan": ["Limit", "->  Sort", "->  Seq Scan on gap_pgvector_hnsw"]}
               for r in rows]
    got = summary_probe.probe_pairs(scanned, {})[0]
    assert (got["plan_is_index"], got["direction"], got["within_margin"]) == (False, None, None)
    assert got["family"] == "excluded"
    assert got["diff"] == pytest.approx(0.4)
    qdrant = summary_probe.probe_pairs([{**r, "store": "qdrant-hnsw", "plan": None}
                                        for r in rows], {})[0]
    assert (qdrant["plan_is_index"], qdrant["direction"]) == (None, "higher")


def test_geometry_links_rank_contrast_against_recall():
    """Within the questions, recall falls as rc10 rises: rho -1. Pooled with two
    held-out chunks at full recall, the ranks are x 1..5 and y 4 2 1 4 4, so rho is
    2 / sqrt(10 * 8)."""
    rows = [row("questions/QI", "P0", 0, [1.0, 0.5, 0.0]), row("held-out", "P0", 0, [1.0, 1.0])]
    geometry = [geo("questions/QI", f"Q{i}", rc, corpus="vault-XL")
                for i, rc in enumerate((1.1, 1.2, 1.3))]
    geometry += [geo("held-out", i, rc, corpus="vault-XL") for i, rc in enumerate((1.5, 1.6))]
    links = {(r["measure"], r["scope"]): r for r in summary_geometry.geometry_links(rows, geometry)}
    assert links[("rc10", "questions")]["rho"] == pytest.approx(-1.0)
    assert links[("rc10", "questions")]["n"] == 3
    assert links[("rc10", "pooled")]["rho"] == pytest.approx(2 / 80 ** 0.5)
    assert links[("rc10", "pooled")]["n"] == 5
    assert links[("rc10", "pooled")]["store"] == "pgvector-hnsw"

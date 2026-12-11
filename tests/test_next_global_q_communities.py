"""The link graph, the two-level Leiden partition, its hash, and the stored rows."""

import os
import subprocess
import sys

import networkx as nx
import pytest

from lrr.corpus import ROOT
from lrr.next import common
from lrr.next.global_q import communities

HAVE_S = (ROOT / "data" / "vault" / "S" / "MANIFEST.json").exists()
HAVE_L = (ROOT / "data" / "vault" / "L" / "MANIFEST.json").exists()
V1 = {"code": "aaaa111111", "commit": "abc1234"}


def triangles() -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(6))
    graph.add_edges_from([(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)])
    return graph


def test_two_disconnected_triangles_are_two_top_level_communities():
    levels = communities.detect(triangles())
    assert sorted(map(sorted, levels["C0"])) == [[0, 1, 2], [3, 4, 5]]
    for community in levels["C1"]:
        assert any(set(community) <= set(top) for top in levels["C0"])
    assert sorted(n for c in levels["C1"] for n in c) == list(range(6))


def test_the_partition_hash_is_the_same_for_the_same_graph():
    first = communities.partition_sha(communities.detect(triangles()))
    second = communities.partition_sha(communities.detect(triangles()))
    assert first == second
    assert len(first) == 64


def test_the_link_graph_labels_notes_in_sorted_title_order(bench):
    graph, titles = communities.link_graph(bench.index.vault)
    assert titles == ["Alpha", "Beta", "Delta", "Gamma"]
    # Frontmatter links count: Alpha and Beta name Delta as lead, and Alpha links Gamma.
    assert sorted(graph.edges) == [(0, 2), (0, 3), (1, 2)]
    assert list(graph.nodes) == [0, 1, 2, 3]


@pytest.mark.skipif(not HAVE_S, reason="data/vault/S is not generated")
def test_the_partition_does_not_depend_on_the_hash_seed():
    code = ("from lrr.next.global_q import communities as c; "
            "print(c.partition_sha(c.detect(c.link_graph(c.vault_of('vault-S'))[0])))")
    shas = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                              text=True, check=True, cwd=ROOT)
        shas.add(done.stdout.strip())
    assert len(shas) == 1
    assert len(shas.pop()) == 64


def _check(rows: list[dict], c0: int, c1: int, notes: tuple[int, int], tokens: int) -> None:
    top = [r for r in rows if r["level"] == "C0"]
    sub = [r for r in rows if r["level"] == "C1"]
    assert (len(top), len(sub)) == (c0, c1)
    assert (min(r["notes"] for r in sub), max(r["notes"] for r in sub)) == notes
    assert max(r["tokens"] for r in sub) == tokens
    assert all(len(r["divisions"]) == 1 for r in top)
    assert len({r["partition_sha"] for r in rows}) == 1
    by_index = {r["community"]: r for r in top}
    for r in sub:
        assert set(r["members"]) <= set(by_index[r["parent"]]["members"])


@pytest.mark.skipif(not HAVE_S, reason="data/vault/S is not generated")
def test_small_vault_communities():
    _check(communities.build("vault-S"), 5, 30, (4, 22), 4001)


@pytest.mark.skipif(not HAVE_L, reason="data/vault/L is not generated")
def test_large_vault_communities():
    _check(communities.build("vault-L"), 40, 247, (3, 24), 4099)


def test_load_refuses_a_partition_of_another_vault(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    rows = [{"level": "C0", "community": 0, "parent": None, "members": ["Alpha", "Beta"],
             "vault_sha": "old", "partition_sha": "p", **V1},
            {"level": "C1", "community": 0, "parent": 0, "members": ["Alpha"],
             "vault_sha": "old", "partition_sha": "p", **V1},
            {"level": "C1", "community": 1, "parent": 0, "members": ["Beta"],
             "vault_sha": "old", "partition_sha": "p", **V1}]
    common.write_rows("global_q", "communities__toy", rows)
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "old")
    assert communities.load("toy", "C1") == [["Alpha"], ["Beta"]]
    assert communities.load("toy", "C0") == [["Alpha", "Beta"]]
    monkeypatch.setattr(communities, "current_vault_sha", lambda corpus: "new")
    with pytest.raises(ValueError, match="vault"):
        communities.load("toy", "C1")


def test_load_refuses_a_missing_partition(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    with pytest.raises(FileNotFoundError, match="communities"):
        communities.load("toy", "C1")


def test_structure_counts_sizes_and_divisions():
    rows = [{"level": "C0", "members": ["a", "b", "c"], "notes": 3, "tokens": 30,
             "divisions": [0]},
            {"level": "C0", "members": ["d", "e", "f"], "notes": 3, "tokens": 50,
             "divisions": [1, 2]}]
    out = communities.structure(rows, triangles(), ["a", "b", "c", "d", "e", "f"])
    top = out["C0"]
    assert top["communities"] == 2
    assert top["single_division"] == 1
    assert (top["notes_min"], top["notes_max"], top["tokens_max"]) == (3, 3, 50)
    assert top["modularity"] == pytest.approx(0.5)


def test_the_partition_hash_of_two_triangles_is_fixed():
    # Each triangle is one community at both levels; the digest is the sha256 of
    # {"C0": [[0, 1, 2], [3, 4, 5]], "C1": [[0, 1, 2], [3, 4, 5]]} with sorted keys.
    levels = communities.detect(triangles())
    assert levels == {"C0": [[0, 1, 2], [3, 4, 5]], "C1": [[0, 1, 2], [3, 4, 5]]}
    assert communities.partition_sha(levels)[:12] == "3af85858f47b"
    assert communities.partition_sha({"C0": [[0, 1, 2], [3, 4, 5]],
                                      "C1": [[0, 1], [2], [3, 4, 5]]})[:12] != "3af85858f47b"


@pytest.mark.skipif(not HAVE_S, reason="data/vault/S is not generated")
def test_the_small_vault_partition_hash_is_the_published_trial_one():
    rows = communities.build("vault-S")
    assert rows[0]["partition_sha"][:12] == "8bdb586429bd"


def test_timing_warms_up_each_size_then_alternates_the_sizes(monkeypatch):
    calls: list[str] = []
    graphs = {"vault-S": triangles(), "vault-L": nx.path_graph(4)}
    names = {id(graph): corpus for corpus, graph in graphs.items()}

    def detect(graph):
        calls.append(names[id(graph)])
        return {"C0": [[0]], "C1": [[0]]}

    monkeypatch.setattr(communities, "vault_of", lambda corpus: corpus)
    monkeypatch.setattr(communities, "link_graph", lambda corpus: (graphs[corpus], []))
    monkeypatch.setattr(communities, "stored_sha",
                        lambda corpus: communities.partition_sha({"C0": [[0]], "C1": [[0]]}))
    monkeypatch.setattr(communities, "detect", detect)
    rows = communities.time_rounds(["vault-S", "vault-L"], rounds=2, runs=1)
    # One untimed run per size first, then round 0 in the given order, round 1 reversed.
    assert calls == ["vault-S", "vault-L", "vault-S", "vault-L", "vault-L", "vault-S"]
    assert [(r["round"], r["corpus"]) for r in rows] == [
        (0, "vault-S"), (0, "vault-L"), (1, "vault-L"), (1, "vault-S")]
    assert all(r["matches_stored"] for r in rows)


def test_each_size_keeps_its_own_timing_file():
    assert communities.timing_name("vault-S") == "timing__communities__vault-S"
    assert communities.timing_name("vault-L") == "timing__communities__vault-L"

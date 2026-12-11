"""The local stores are driven for real, on 300 random vectors: an exact store must
return exactly what a brute-force scan returns."""

import numpy as np
import pytest

from lrr.bench import data as bench_data
from lrr.bench import graph as bench_graph
from lrr.bench import run_graph
from lrr.bench.data import BenchData, K, exact_kth
from lrr.bench.graph import (
    MemoryGraph,
    Neo4jGraph,
    SqliteGraph,
    load_graph,
    reference,
    timed_load,
    two_hops,
)
from lrr.bench.lexical import PostgresFts, SqliteFts, terms
from lrr.bench.steps import StoreSteps
from lrr.bench.stores_local import LanceStore, NumpyStore, SqliteVecStore, tree_bytes
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.corpus import ROOT


def unit(rows: int, dim: int, seed: int) -> np.ndarray:
    raw = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def data() -> BenchData:
    vectors, queries = unit(300, 16, 7), unit(12, 16, 8)
    return BenchData("T", [f"text {i}" for i in range(300)], [f"doc{i // 3}" for i in range(300)],
                     vectors, [f"q{i}" for i in range(12)], queries, exact_kth(vectors, queries))


def test_exact_kth_is_the_score_of_the_kth_best_row():
    vectors = np.eye(3, dtype=np.float32)
    query = np.array([[0.9, 0.4, 0.1]], dtype=np.float32)
    assert exact_kth(vectors, query, k=2)[0] == pytest.approx(0.4)


def test_recall_counts_each_true_neighbour_once_and_ignores_bad_ids(data):
    scores = data.vectors @ data.query_vectors[0]
    best = np.argsort(-scores)[:K].tolist()
    assert data.recall(0, best) == 1.0
    assert data.recall(0, best[:5]) == 0.5
    assert data.recall(0, [best[0], best[0], -1, 10_000]) == 0.1
    worst = np.argsort(scores)[:K].tolist()
    assert data.recall(0, worst) == 0.0


@pytest.mark.parametrize("make", [
    NumpyStore, SqliteVecStore, lambda root: LanceStore(root, indexed=False)],
    ids=["numpy", "sqlite-vec", "lancedb"])
def test_an_exact_store_returns_the_brute_force_top_ten(make, data, tmp_path):
    store = make(tmp_path)
    store.drop()  # dropping a store that was never built must not fail
    store.build(data)
    for i, query in enumerate(data.query_vectors):
        rows = store.search(query, K, "exact")
        assert len(rows) == K
        assert data.recall(i, rows) == 1.0, (store.name, i)
    first = store.search(data.query_vectors[0], K, "exact")
    assert first[0] == int(np.argmax(data.vectors @ data.query_vectors[0]))  # best row first
    assert store.size_bytes()["allocated"] > 0
    assert "full scan" in str(store.info()["index"])
    store.drop()
    assert tree_bytes(tmp_path)["apparent"] == 0 or store.name == "sqlite-vec"


SCOPES = {
    "numpy": "the .npy file",
    "sqlite-vec": "the SQLite database file",
    "lancedb": "the table folder: data files, version manifests and any index",
}


@pytest.mark.parametrize("make", [
    NumpyStore, SqliteVecStore, lambda root: LanceStore(root, indexed=False)],
    ids=["numpy", "sqlite-vec", "lancedb"])
def test_a_local_store_says_what_its_size_covers_and_needs_no_fresh_start(make, data, tmp_path):
    store = make(tmp_path)
    store.build(data)
    assert store.info()["size_scope"] == SCOPES[store.name]
    assert store.fresh() is None  # drop() deletes the file or folder, so a build starts empty
    assert store.settle() == {}


def test_the_lance_index_records_its_partition_count_and_each_setting_s_probes(data, tmp_path):
    store = LanceStore(tmp_path, indexed=True)
    store.build(data)
    info = store.info()
    assert info["index_error"] == ""
    assert info["ivf_partitions"] == 1  # lancedb 0.42.1 makes one partition below ~1M rows
    probes = {"minimum_nprobes": "1", "maximum_nprobes": "None", "partitions_searched": 1}
    assert info["probes"] == {"ef15": {"ef": 15, "refine_factor": 0, **probes},
                              "ef100": {"ef": 100, "refine_factor": 0, **probes},
                              "ef400-refine10": {"ef": 400, "refine_factor": 10, **probes}}


def test_a_lance_index_can_be_asked_for_a_partition_count(data, tmp_path):
    store = LanceStore(tmp_path, indexed=True, partitions=4)
    assert store.name == "lancedb-hnsw-4part"
    store.build(data)
    info = store.info()
    assert (info["index_error"], info["ivf_partitions"]) == ("", 4)
    assert info["probes"]["ef15"]["minimum_nprobes"] == "1"


def test_the_indexed_lance_table_answers_every_variant_with_valid_rows(data, tmp_path):
    store = LanceStore(tmp_path, indexed=True)
    store.build(data)
    info = store.info()
    assert info["index_error"] or "IvfHnswSq" in str(info["index"])
    for variant in store.variants:
        rows = store.search(data.query_vectors[0], K, variant)
        assert len(set(rows)) == K
        assert all(0 <= r < 300 for r in rows)
    # refining with the full vectors undoes the quantisation error on this small table
    assert data.recall(0, store.search(data.query_vectors[0], K, "ef400-refine10")) == 1.0


def test_tree_bytes_separates_file_length_from_blocks_on_disk(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"x" * 5000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"y" * 10)
    sizes = tree_bytes(tmp_path)
    assert sizes["apparent"] == 5010
    assert sizes["allocated"] >= 5010 and sizes["allocated"] % 512 == 0
    assert tree_bytes(tmp_path / "a.bin")["apparent"] == 5000


def test_load_pairs_the_vault_chunks_with_the_vault_questions(monkeypatch):
    monkeypatch.setattr(bench_data, "embed", lambda texts, *a, **k: unit(len(texts), 8, 1))
    loaded = bench_data.load("S")
    assert (len(loaded.texts), len(loaded.queries)) == (430, 180)
    assert loaded.vectors.shape == (430, 8)
    assert loaded.kth.shape == (180,)
    assert loaded.docs[0] in loaded.texts[0]  # a chunk carries its note's title


def test_terms_are_lowercased_distinct_words():
    assert terms("What's INC-1083? what") == ["what", "s", "inc", "1083"]


def test_an_accented_word_stays_one_term_as_in_the_retrieval_index():
    # an ASCII-only split cut "Cái" into "c" and "i", which can never match the index
    assert terms("the Cái River") == ["the", "cái", "river"]


def test_every_store_the_benchmarks_run_takes_the_harness_steps():
    stores = [NumpyStore, SqliteVecStore, LanceStore, QdrantStore, PgvectorStore, SqliteFts,
              PostgresFts, MemoryGraph, SqliteGraph, Neo4jGraph]
    assert [s.__name__ for s in stores if not issubclass(s, StoreSteps)] == []


def test_sqlite_fts_ranks_by_bm25_and_survives_query_syntax(tmp_path):
    texts = ["kiwi once and other words here", "kiwi kiwi banana", "mango only"]
    fts = SqliteFts(tmp_path)
    fts.build(BenchData("T", texts, ["a", "b", "c"], np.zeros((3, 1), np.float32), [],
                        np.zeros((0, 1), np.float32), np.zeros(0)))
    assert fts.search("kiwi", 10, "bm25") == [1, 0]
    assert fts.search('mango" OR (', 10, "bm25") == [2]
    assert fts.search("?!", 10, "bm25") == []
    assert fts.size_bytes()["apparent"] > 0
    assert fts.info()["size_scope"] == "the SQLite database file"
    assert (fts.fresh(), fts.settle()) == (None, {})
    fts.drop()
    assert not fts.path.exists()


@pytest.fixture
def toy_graph(bench):
    return load_graph(bench.index.vault.root)


def test_links_are_read_from_the_files_and_walked_both_ways(toy_graph):
    assert sorted(toy_graph.edges) == [("Alpha", "Delta"), ("Alpha", "Gamma"), ("Beta", "Delta"),
                                       ("Delta", "Alpha")]
    near = reference(toy_graph)
    assert near == {"Alpha": {"Delta", "Gamma"}, "Beta": {"Delta"}, "Gamma": {"Alpha"},
                    "Delta": {"Alpha", "Beta"}}
    assert two_hops(near, "Gamma") == {"Alpha", "Delta"}
    assert two_hops(near, "Beta") == {"Delta", "Alpha"}


def test_parsing_the_vault_is_timed_once_on_its_own(toy_graph, monkeypatch):
    clock = iter([10.0, 12.5])
    monkeypatch.setattr(bench_graph.time, "perf_counter", lambda: next(clock))
    data, seconds = timed_load(toy_graph.root)
    assert seconds == 2.5
    assert sorted(data.edges) == sorted(toy_graph.edges)


def test_the_dict_is_built_from_the_parsed_links_without_reading_the_files(toy_graph,
                                                                           monkeypatch):
    def no_parsing(_root):
        raise AssertionError("build must not parse the Markdown files again")

    monkeypatch.setattr(bench_graph, "load_graph", no_parsing)
    store = MemoryGraph()
    assert store.build(toy_graph) == {}
    assert store.near == reference(toy_graph)
    assert store.info()["size_scope"] == "nothing on disk: the dict lives in memory"


def test_run_graph_records_the_parse_time_once_for_every_store(monkeypatch, toy_graph):
    seen: dict = {}

    class NoNeo4j:
        name = "neo4j"

    def capture(path, base, stores, *args, **kwargs):
        seen.update(base=base, stores=[s.name for s in stores], data=args[0])
        return path

    times = iter([1.23456, 2.5, 0.75])
    monkeypatch.setattr(run_graph, "timed_load", lambda root: (toy_graph, next(times)))
    monkeypatch.setattr(run_graph, "Neo4jGraph", NoNeo4j)
    monkeypatch.setattr(run_graph.harness, "run", capture)
    run_graph.run("S", builds=3, rounds=1)
    # the parse is repeated as often as the builds, so it has a spread like build_s
    assert seen["base"]["parse_s"] == [1.2346, 2.5, 0.75]
    assert seen["stores"] == ["markdown+dict", "sqlite-edges", "neo4j"]
    assert seen["data"] is toy_graph


def test_both_local_graph_stores_agree_with_the_reference_on_the_toy_vault(toy_graph, tmp_path):
    near = reference(toy_graph)
    for store in (MemoryGraph(), SqliteGraph(tmp_path)):
        store.drop()
        store.build(toy_graph)
        for title in toy_graph.titles:
            assert set(store.search(title, 0, "hop1")) == near[title], (store.name, title)
            assert set(store.search(title, 0, "hop2")) == two_hops(near, title), (store.name, title)
        assert store.info()
        store.size_bytes()


def test_the_sqlite_graph_matches_the_reference_on_every_note_of_the_small_vault(tmp_path):
    graph = load_graph(ROOT / "data" / "vault" / "S")
    assert (len(graph.titles), len(graph.edges)) == (395, 1558)
    near = reference(graph)
    store = SqliteGraph(tmp_path)
    store.build(graph)
    for title in graph.titles:
        hop1 = store.search(title, 0, "hop1")
        assert len(hop1) == len(set(hop1))
        assert set(hop1) == near[title]
        assert set(store.search(title, 0, "hop2")) == two_hops(near, title)

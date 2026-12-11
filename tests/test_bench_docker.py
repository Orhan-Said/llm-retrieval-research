"""The server-backed stores, driven for real against the containers in
docker-compose.yml. Off by default, because they need Docker and because they
rebuild the tables the storage benchmark uses:

    docker compose up -d postgres qdrant neo4j && LRR_DOCKER_TESTS=1 uv run pytest tests/test_bench_docker.py
"""

import os
import subprocess

import numpy as np
import pytest

from lrr.bench.data import BenchData, K, exact_kth
from lrr.bench.graph import Neo4jGraph, load_graph, reference, two_hops
from lrr.bench.lexical import PostgresFts
from lrr.bench.stores_server import PgvectorStore, QdrantStore, container_bytes

pytestmark = pytest.mark.skipif(os.environ.get("LRR_DOCKER_TESTS") != "1",
                                reason="set LRR_DOCKER_TESTS=1 with the containers running")


def unit(rows: int, dim: int, seed: int) -> np.ndarray:
    raw = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def data() -> BenchData:
    vectors, queries = unit(500, 32, 3), unit(10, 32, 4)
    return BenchData("T", [f"text {i}" for i in range(500)], [f"d{i}" for i in range(500)],
                     vectors, [f"q{i}" for i in range(10)], queries, exact_kth(vectors, queries))


def test_pgvector_without_an_index_is_exact_and_reports_a_sequential_scan(data):
    store = PgvectorStore(indexed=False)
    store.drop()
    phases = store.build(data)
    assert set(phases) == {"load_s", "index_s"}
    assert all(data.recall(i, store.search(q, K, "exact")) == 1.0
               for i, q in enumerate(data.query_vectors))
    store.use_variant("exact", data.query_vectors[0], K)
    assert any("Seq Scan" in line for line in store.info()["plans"]["exact"])
    assert store.size_bytes()["allocated"] > 0
    store.floor()
    store.drop()


def test_pgvector_hnsw_builds_the_graph_it_was_asked_for(data):
    store = PgvectorStore(indexed=True, m=32, ef_construction=200)
    assert store.name == "pgvector-hnsw-m32"
    store.drop()
    store.build(data)
    definition = store.db.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'pgvector_hnsw_m32_hnsw'").fetchone()
    assert definition is not None
    assert "m='32'" in definition[0] and "ef_construction='200'" in definition[0]
    assert store.info()["hnsw_index_bytes"] > 0
    store.use_variant("ef40", data.query_vectors[0], K)
    plan = store.info()["plans"]["ef40"]
    assert plan[0].startswith("Limit") and any("Scan" in line for line in plan)
    recalls = [data.recall(i, store.search(q, K, "ef1000"))
               for i, q in enumerate(data.query_vectors)]
    assert len(store.search(data.query_vectors[0], K, "ef40")) == K
    assert min(recalls) >= 0.9  # 500 random vectors: a wide search should miss almost nothing
    store.drop()


def test_qdrant_scans_small_collections_and_exact_search_is_exact(data):
    store = QdrantStore(forced=False)
    store.drop()
    phases = store.build(data)
    assert "settle_s" in phases
    info = store.info()
    assert (info["status"], info["points"], info["indexed_vectors"]) == ("green", 500, 0)
    for variant in ("default", "ef256", "exact"):
        assert all(data.recall(i, store.search(q, K, variant)) == 1.0
                   for i, q in enumerate(data.query_vectors)), variant
    sizes = store.size_bytes()
    assert sizes["segments_allocated"] > 0 and sizes["wal_allocated"] > 0
    assert sizes["segments_allocated"] + sizes["wal_allocated"] <= sizes["allocated"]
    assert list(store.settle()) == ["settle_wait_s"]
    store.floor()
    store.drop()
    # the folder the size is read from goes with the collection, so the next build
    # starts from nothing without a restart
    gone = subprocess.run(["docker", "exec", "lrr-qdrant-1", "test", "-e",
                           "/qdrant/storage/collections/qdrant"], check=False)
    assert gone.returncode == 1


def test_qdrant_can_be_made_to_index_a_small_collection(data):
    store = QdrantStore(forced=True)
    store.drop()
    store.build(data)
    assert store.info()["indexed_vectors"] == 500
    assert data.recall(0, store.search(data.query_vectors[0], K, "exact")) == 1.0
    store.drop()


def test_container_sizes_come_back_as_two_positive_numbers():
    sizes = container_bytes("lrr-qdrant-1", "/qdrant/storage")
    assert sizes["allocated"] > 0 and sizes["apparent"] > 0


def test_postgres_full_text_search_finds_the_matching_rows():
    texts = ["kiwi once and other words here", "kiwi kiwi banana", "mango only"]
    store = PostgresFts()
    store.drop()
    store.build(BenchData("T", texts, ["a", "b", "c"], np.zeros((3, 1), np.float32), [],
                          np.zeros((0, 1), np.float32), np.zeros(0)))
    assert sorted(store.search("kiwi", 10, "ts_rank")) == [0, 1]
    assert store.search("mango (", 10, "ts_rank_cd") == [2]
    assert store.search("?!", 10, "ts_rank") == []
    assert store.size_bytes()["allocated"] > 0
    assert store.info()
    store.floor()
    store.drop()


def test_neo4j_traversals_match_the_reference(bench):
    graph = load_graph(bench.index.vault.root)
    near = reference(graph)
    store = Neo4jGraph()
    store.drop()
    store.build(graph)
    for title in graph.titles:
        assert set(store.search(title, 0, "hop1")) == near[title], title
        assert set(store.search(title, 0, "hop2")) == two_hops(near, title), title
    assert store.size_bytes()["allocated"] > 0
    assert store.info()
    store.floor()
    store.drop()


def test_neo4j_starts_empty_after_fresh_and_keeps_its_data_through_the_clean_restart(bench):
    """Recreates the lrr_neo4j volume, which holds nothing but benchmark data."""
    graph = load_graph(bench.index.vault.root)
    store = Neo4jGraph()
    store.fresh()
    empty = store.session.run("MATCH (n) RETURN count(n)").single()
    assert empty is not None and empty[0] == 0
    store.build(graph)
    assert list(store.settle()) == ["restart_s"]
    assert store.info()["relationships"] == len(graph.edges)
    sizes = store.size_bytes()
    assert sizes["allocated"] > 0 and sizes["transaction_logs_allocated"] > 0
    near = reference(graph)
    assert set(store.search(graph.titles[0], 0, "hop1")) == near[graph.titles[0]]
    store.drop()

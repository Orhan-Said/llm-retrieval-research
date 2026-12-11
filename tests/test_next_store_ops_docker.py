"""store_ops against the running Postgres and Qdrant containers, on `ops_test_` names
only. Skipped unless LRR_DOCKER_TESTS=1:

    LRR_DOCKER_TESTS=1 uv run pytest tests/test_next_store_ops_docker.py -o addopts=''

pgvector's iterative scan off loses rows under a selective filter when the HNSW
index is forced, and strict_order does not; the HNSW table carries only its primary
key and its HNSW index; a Qdrant collection with payload indexes answers a filtered
pass exactly without the large-cardinality path; the published objects survive.
"""

import os

import numpy as np
import psycopg
import pytest
from next_store_ops_toy import toy_meta, unit
from qdrant_client import QdrantClient

from lrr.next.store_ops.meta import ChunkMeta, filtered_recall, filtered_truth, mask
from lrr.next.store_ops.pg_store import MetaPgvector
from lrr.next.store_ops.qdrant_store import MetaQdrant, path_delta, read_telemetry
from lrr.next.store_ops.settings import POSTGRES, QDRANT, Cond, Filter

pytestmark = pytest.mark.skipif(os.environ.get("LRR_DOCKER_TESTS") != "1",
                                reason="set LRR_DOCKER_TESTS=1 with the containers running")

ROWS, DIM, QUERIES = 500, 32, 10
# Division is row % 50, so division 0 holds 2 percent of the rows (10 of 500).
TWO_PERCENT = Filter("two", "test", 0.02, (Cond("division", "lt", 1),))


@pytest.fixture(scope="module")
def data():
    base = toy_meta(ROWS // 10)
    meta = ChunkMeta(division=np.arange(ROWS) % 50, type=base.type, severity=base.severity,
                     year=base.year)
    return np.arange(ROWS), unit(ROWS, DIM, 1), unit(QUERIES, DIM, 2), meta


@pytest.fixture
def hnsw(data):
    ids, vectors, _queries, meta = data
    store = MetaPgvector("ops_test_hnsw", indexed=True, btree=False,
                         variants=("off-forced", "strict-forced"))
    store.drop()
    store.build(ids, vectors, meta)
    yield store
    store.drop()
    store.close()


def test_iterative_scan_off_loses_rows_that_strict_order_finds(hnsw, data):
    _ids, _vectors, queries, _meta = data
    returned = {}
    for variant in ("off-forced", "strict-forced"):
        hnsw.use_variant(variant, TWO_PERCENT, queries[0], 10)
        returned[variant] = [len(hnsw.search(q, 10, variant, TWO_PERCENT)) for q in queries]
    assert min(returned["off-forced"]) < 10
    assert returned["strict-forced"] == [10] * QUERIES


def test_hnsw_table_has_only_its_key_and_hnsw_index(hnsw):
    with psycopg.connect(POSTGRES) as db:
        names = sorted(r[0] for r in db.execute(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'ops_test_hnsw'").fetchall())
    assert names == ["ops_test_hnsw_hnsw", "ops_test_hnsw_pkey"]


def test_qdrant_payload_index_answers_exactly_without_large_cardinality(data):
    ids, vectors, queries, meta = data
    store = MetaQdrant("ops_test_indexed", payload_index=True, variants=("indexed",))
    store.drop()
    try:
        store.build(ids, vectors, meta)
        m = mask(TWO_PERCENT, meta)
        truth = filtered_truth(vectors, queries, m)
        store.use_variant("indexed", TWO_PERCENT, queries[0], 10)
        before = read_telemetry(store.obj)
        answers = [store.search(q, 10, "indexed", TWO_PERCENT) for q in queries]
        paths = path_delta(before, read_telemetry(store.obj), QUERIES)
        recall = [filtered_recall(vectors, q, rows, float(truth.kth[i]), m)[0]
                  for i, (q, rows) in enumerate(zip(queries, answers, strict=True))]
    finally:
        store.drop()
    assert paths["status"] == "ok"
    assert paths["filtered_large_cardinality"] == 0
    assert recall == [1.0] * QUERIES


def test_published_objects_are_still_there():
    with psycopg.connect(POSTGRES) as db:
        tables = {r[0] for r in db.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()}
    client = QdrantClient(**QDRANT, prefer_grpc=False)
    collections = {c.name for c in client.get_collections().collections}
    client.close()
    assert {"pgvector", "pgvector_hnsw", "pgvector_hnsw_m32"} <= tables
    assert "qdrant" in collections
    assert not any(name.startswith("ops_test_") for name in tables | collections)

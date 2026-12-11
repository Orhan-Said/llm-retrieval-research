"""The probe's stores under names of their own, the check on other running services
and the check that the published tables and collections were left alone. No
server is contacted: connections and clients are replaced."""

import subprocess

import pytest

from lrr.bench import stores_server
from lrr.next.embed_gap import stores


class FakeDb:
    def __init__(self) -> None:
        self.statements: list[str] = []

    def execute(self, statement, *_args, **_kwargs):
        self.statements.append(str(statement))
        return self


class FakeClient:
    def __init__(self, **_kwargs) -> None:
        pass


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(stores_server.psycopg, "connect", lambda *_a, **_k: FakeDb())
    monkeypatch.setattr(stores_server, "register_vector", lambda _db: None)
    monkeypatch.setattr(stores_server, "QdrantClient", FakeClient)


def test_pgvector_tables_get_the_gap_prefix_and_keep_the_store_name(offline):
    store = stores.GapPgvector(indexed=True)
    assert store.table.as_string() == '"gap_pgvector_hnsw"'
    assert store.index.as_string() == '"gap_pgvector_hnsw_hnsw"'
    assert store.name == "pgvector-hnsw"
    denser = stores.GapPgvector(indexed=True, m=32, ef_construction=200)
    assert denser.table.as_string() == '"gap_pgvector_hnsw_m32"'
    assert stores.table_or_collection(store) == "gap_pgvector_hnsw"


def test_qdrant_collections_get_the_gap_prefix(offline):
    store = stores.GapQdrant(forced=True, segments=1)
    assert store.collection == "gap_qdrant_hnsw_1seg"
    assert store.name == "qdrant-hnsw-1seg"
    assert stores.GapQdrant(forced=True).collection == "gap_qdrant_hnsw"
    assert stores.table_or_collection(store) == "gap_qdrant_hnsw_1seg"


def test_other_running_services_stop_the_probe():
    assert stores.check_services(["postgres", "qdrant"]) is None
    with pytest.raises(RuntimeError, match="paradedb"):
        stores.check_services(["postgres", "qdrant", "paradedb"])
    with pytest.raises(RuntimeError, match="qdrant"):
        stores.check_services(["postgres"])


def test_running_services_reads_docker_compose():
    def run(args, **_kwargs):
        assert args[-3:] == ["--status", "running", "--services"]
        return subprocess.CompletedProcess(args, 0, stdout="postgres\nqdrant\n\n", stderr="")

    assert stores.running_services(run=run) == ["postgres", "qdrant"]

    def broken(args, **_kwargs):
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="no daemon")

    with pytest.raises(RuntimeError, match="no daemon"):
        stores.running_services(run=broken)


def test_the_snapshot_check_names_what_changed_and_ignores_gap_names():
    before = {"postgres/pgvector_hnsw": 34220, "qdrant/qdrant_hnsw": 34220}
    assert stores.snapshot_changes(before, {**before, "postgres/gap_x": 5}) == []
    assert stores.snapshot_changes(before, {"postgres/pgvector_hnsw": 10}) == [
        "postgres/pgvector_hnsw: 34220 rows before, 10 after",
        "qdrant/qdrant_hnsw: 34220 rows before, gone after"]
    assert stores.is_mine("gap_pgvector_hnsw") and not stores.is_mine("pgvector_hnsw")


def test_tables_of_other_sessions_are_reported_but_not_failed():
    before = {"postgres/pgvector": 34400, "postgres/ops_writes": 344, "qdrant/gap_x": 3}
    after = {"postgres/pgvector": 34400, "postgres/ops_writes": 430}
    assert stores.snapshot_changes(before, after) == []
    assert stores.other_changes(before, after) == [
        "postgres/ops_writes: 344 rows before, 430 after"]

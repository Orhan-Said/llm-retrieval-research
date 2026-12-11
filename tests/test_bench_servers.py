"""The server-backed stores driven against fakes: what they send to Postgres, Qdrant,
Neo4j and Docker, without any of them running. tests/test_bench_docker.py drives
the same stores against the real containers."""

import subprocess
import types

import numpy as np
import pytest

from lrr.bench import compose, graph, stores_server
from lrr.bench.graph import Neo4jGraph
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.corpus import ROOT

COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml")]
SEQ_PLAN = [("Limit  (cost=28.05..28.08 rows=10 width=12)",),
            ("  ->  Sort  (cost=28.05..29.30 rows=500 width=12)",),
            ("        Sort Key: ((embedding <#> $1))",),
            ("        ->  Seq Scan on pgvector_hnsw  (cost=0.00..17.25 rows=500 width=12)",)]


class FakeConnection:
    def __init__(self):
        self.sent: list[tuple[str, object, object]] = []

    def execute(self, query, params=None, *, prepare=None):
        text = query if isinstance(query, str) else query.as_string(None)
        self.sent.append((text, params, prepare))
        rows = SEQ_PLAN if text.startswith("EXPLAIN") else [(7,), (3,)]
        return types.SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: (8192,))


@pytest.fixture
def pg(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(stores_server.psycopg, "connect", lambda *a, **k: connection)
    monkeypatch.setattr(stores_server, "register_vector", lambda _db: None)
    store = PgvectorStore(indexed=True)
    connection.sent.clear()
    return store, connection


SELECT = 'SELECT id FROM "pgvector_hnsw" ORDER BY embedding <#> %s LIMIT 10'


def test_pgvector_records_the_plan_of_the_timed_statement_right_after_its_setting(pg):
    store, connection = pg
    probe = np.ones(3, dtype=np.float32)
    store.use_variant("ef40", probe, 10)
    assert [(text, prepare) for text, _, prepare in connection.sent] == [
        ("SET hnsw.ef_search = 40", None), ("EXPLAIN " + SELECT, False)]
    assert connection.sent[1][1] == (probe,)
    connection.sent.clear()
    assert store.search(probe, 10, "ef40") == [7, 3]
    # the timed query is the same text, planned afresh each time so a cached plan
    # from an earlier setting cannot run under this one; the setting is not re-sent
    assert [(text, prepare) for text, _, prepare in connection.sent] == [(SELECT, False)]
    info = store.info()
    # the plan's nodes, however many detail lines Postgres puts between them
    assert info["plans"] == {"ef40": [
        "Limit  (cost=28.05..28.08 rows=10 width=12)",
        "->  Sort  (cost=28.05..29.30 rows=500 width=12)",
        "->  Seq Scan on pgvector_hnsw  (cost=0.00..17.25 rows=500 width=12)"]}
    assert info["size_scope"] == ("table, its indexes and TOAST (pg_total_relation_size), "
                                  "without WAL")


def test_pgvector_still_applies_a_setting_it_was_not_told_about_first(pg):
    store, connection = pg
    store.search(np.ones(3, dtype=np.float32), 10, "ef200")
    assert [text for text, _, _ in connection.sent] == ["SET hnsw.ef_search = 200", SELECT]
    assert store.info()["plans"] == {}


class FakeQdrantClient:
    def __init__(self, **_kwargs):
        pass

    def get_collection(self, _name):
        config = types.SimpleNamespace(
            optimizer_config=types.SimpleNamespace(indexing_threshold=10000),
            hnsw_config=types.SimpleNamespace(model_dump=lambda **_: {"m": 16}))
        return types.SimpleNamespace(status="green", points_count=5, indexed_vectors_count=0,
                                     segments_count=4, config=config)


@pytest.fixture
def qdrant(monkeypatch):
    monkeypatch.setattr(stores_server, "QdrantClient", FakeQdrantClient)
    return QdrantStore(forced=False)


def test_qdrant_size_splits_segments_from_the_write_ahead_log(qdrant, monkeypatch):
    sizes = {"/qdrant/storage/collections/qdrant": {"allocated": 100, "apparent": 90},
             "/qdrant/storage/collections/qdrant/0/segments": {"allocated": 70, "apparent": 60},
             "/qdrant/storage/collections/qdrant/0/wal": {"allocated": 25, "apparent": 24}}
    monkeypatch.setattr(stores_server, "container_bytes", lambda _c, path: sizes[path])
    assert qdrant.size_bytes() == {"allocated": 100, "apparent": 90, "segments_allocated": 70,
                                   "wal_allocated": 25}
    assert qdrant.info()["size_scope"] == (
        "the collection folder: segments, write-ahead log and metadata")


def test_qdrant_settles_once_the_folder_stops_changing(qdrant, monkeypatch):
    now = [0.0]
    readings = iter([{"allocated": 9}, {"allocated": 5}, {"allocated": 3}]
                    + [{"allocated": 3}] * 40)
    monkeypatch.setattr(stores_server.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(stores_server.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(stores_server, "container_bytes", lambda _c, _p: next(readings))
    # changes seen 1 s and 2 s after the first reading, then quiet for 12 s
    assert qdrant.settle() == {"settle_wait_s": 2.0}
    assert now[0] == 14.0


class FakeSession:
    def __init__(self, log):
        self.log = log

    def run(self, query, **_params):
        self.log.append(query)
        return types.SimpleNamespace(consume=lambda: None, single=lambda: (12,))

    def close(self):
        self.log.append("session closed")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class FakeDriver:
    def __init__(self, log):
        self.log = log

    def session(self, database):
        self.log.append(f"session {database}")
        return FakeSession(self.log)

    def close(self):
        self.log.append("driver closed")


@pytest.fixture
def neo4j(monkeypatch):
    log: list[str] = []
    commands: list[list[str]] = []

    def run(command, **kwargs):
        commands.append(command)
        assert kwargs.get("cwd") in (None, ROOT)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(graph.GraphDatabase, "driver", lambda *_a, **_k: FakeDriver(log))
    monkeypatch.setattr(compose.subprocess, "run", run)
    store = Neo4jGraph()
    log.clear()
    return store, log, commands


CONSTRAINT = ("CREATE CONSTRAINT note_title IF NOT EXISTS "
              "FOR (n:Note) REQUIRE n.title IS UNIQUE")


def test_neo4j_starts_each_build_from_a_new_volume(neo4j):
    store, log, commands = neo4j
    store.fresh()
    assert commands == [[*COMPOSE, "rm", "--stop", "--force", "neo4j"],
                        ["docker", "volume", "rm", "lrr_neo4j"],
                        [*COMPOSE, "up", "-d", "neo4j"]]
    assert log[:2] == ["session closed", "driver closed"]
    assert "RETURN 1" in log  # waited until the server answered
    assert log[-1] == CONSTRAINT  # the new database gets its constraint back


def test_neo4j_settles_by_a_clean_restart_which_writes_a_checkpoint(neo4j):
    store, log, commands = neo4j
    result = store.settle()
    assert commands == [[*COMPOSE, "stop", "--timeout", "300", "neo4j"],
                        [*COMPOSE, "start", "neo4j"]]
    assert list(result) == ["restart_s"]
    assert log[-1] == CONSTRAINT


def test_a_volume_that_is_already_gone_is_not_an_error(monkeypatch):
    def run(command, **_kwargs):
        if command[:3] == ["docker", "volume", "rm"]:
            return subprocess.CompletedProcess(command, 1, "", "Error: no such volume: lrr_neo4j")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(compose.subprocess, "run", run)
    compose.recreate("neo4j", "lrr_neo4j")  # does not raise


def test_a_volume_that_cannot_be_removed_stops_the_run(monkeypatch):
    def run(command, **_kwargs):
        if command[:3] == ["docker", "volume", "rm"]:
            return subprocess.CompletedProcess(command, 1, "", "Error: volume is in use")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(compose.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="volume is in use"):
        compose.recreate("neo4j", "lrr_neo4j")


def test_neo4j_size_keeps_the_store_files_and_the_transaction_logs_apart(neo4j, monkeypatch):
    store, _log, _commands = neo4j
    sizes = {"/data/databases/neo4j": {"allocated": 4_000_000, "apparent": 3_000_000},
             "/data/transactions/neo4j": {"allocated": 269_000_000, "apparent": 268_435_456}}
    monkeypatch.setattr(graph, "container_bytes", lambda _c, path: sizes[path])
    assert store.size_bytes() == {"allocated": 4_000_000, "apparent": 3_000_000,
                                  "transaction_logs_allocated": 269_000_000,
                                  "transaction_logs_apparent": 268_435_456}
    assert store.info()["size_scope"] == ("store files of the neo4j database, without its "
                                          "transaction logs or the system database")

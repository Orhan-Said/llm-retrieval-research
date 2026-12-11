"""One filter in four query languages, and the guards that keep every object of the
store_ops follow-up apart from the published benchmark's."""

import types

import pytest
from qdrant_client import models

from lrr.bench import data as bench_data
from lrr.bench import stores_server
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.next.store_ops import settings
from lrr.next.store_ops.dialects import (
    check_name,
    lance_where,
    published_at,
    qdrant_filter,
    sql_where,
    sqlite_where,
)
from lrr.next.store_ops.settings import BY_NAME

SCOPE10, TYPE50, TYPE1 = BY_NAME["scope10"], BY_NAME["type50"], BY_NAME["type1"]
TEXTS = ["division < 40", "type IN ('incident', 'log', 'meeting', 'person')",
         "type = 'incident' AND severity = 'SEV1' AND year = 2023"]


def test_connection_settings_equal_the_published_ones():
    assert settings.POSTGRES == bench_data.POSTGRES
    assert settings.QDRANT == bench_data.QDRANT
    assert settings.K == bench_data.K
    assert settings.QDRANT_CONTAINER == stores_server.CONTAINER


def test_sql_where_writes_literals():
    assert [sql_where(f).as_string(None) for f in (SCOPE10, TYPE50, TYPE1)] == TEXTS


def test_lance_where_matches_sql_text():
    assert [lance_where(f) for f in (SCOPE10, TYPE50, TYPE1)] == TEXTS


def test_sqlite_where_is_parameterised():
    assert sqlite_where(SCOPE10) == ("division < ?", [40])
    assert sqlite_where(TYPE50) == ("type IN (?, ?, ?, ?)",
                                    ["incident", "log", "meeting", "person"])
    assert sqlite_where(BY_NAME["outside1"]) == ("division >= ?", [395])


def test_qdrant_filter_models():
    assert qdrant_filter(SCOPE10) == models.Filter(must=[
        models.FieldCondition(key="division", range=models.Range(lt=40))])
    assert qdrant_filter(TYPE50) == models.Filter(must=[models.FieldCondition(
        key="type", match=models.MatchAny(any=["incident", "log", "meeting", "person"]))])
    assert qdrant_filter(BY_NAME["outside1"]) == models.Filter(must=[
        models.FieldCondition(key="division", range=models.Range(gte=395))])
    assert qdrant_filter(TYPE1).must == [
        models.FieldCondition(key="type", match=models.MatchValue(value="incident")),
        models.FieldCondition(key="severity", match=models.MatchValue(value="SEV1")),
        models.FieldCondition(key="year", match=models.MatchValue(value=2023))]


def test_names_must_be_new():
    assert check_name("ops_filter_hnsw") == "ops_filter_hnsw"
    for bad in ("pgvector_hnsw", "qdrant", "filter_hnsw", "ops_Bad", "ops_x;drop"):
        with pytest.raises(ValueError):
            check_name(bad)


class FakeConnection:
    def __init__(self):
        self.sent: list[str] = []

    def execute(self, query, params=None, *, prepare=None):
        self.sent.append(query if isinstance(query, str) else query.as_string(None))
        return types.SimpleNamespace(fetchall=list, fetchone=lambda: (0,))


def test_published_pgvector_rerun_touches_only_its_new_table(monkeypatch):
    connection = FakeConnection()
    monkeypatch.setattr(stores_server.psycopg, "connect", lambda *a, **k: connection)
    monkeypatch.setattr(stores_server, "register_vector", lambda _db: None)
    store = PgvectorStore(indexed=False)
    connection.sent.clear()
    assert published_at(store, "ops_repro_pgvector") is store
    store.drop()
    store.size_bytes()
    assert connection.sent[0] == 'DROP TABLE IF EXISTS "ops_repro_pgvector"'
    assert not any('"pgvector"' in text for text in connection.sent)
    with pytest.raises(ValueError):
        published_at(store, "pgvector")


def test_published_qdrant_rerun_names_only_its_new_collection(monkeypatch):
    dropped: list[str] = []

    class Client:
        def __init__(self, **_kwargs):
            pass

        def delete_collection(self, name):
            dropped.append(name)

    monkeypatch.setattr(stores_server, "QdrantClient", Client)
    store = published_at(QdrantStore(forced=False), "ops_repro_qdrant")
    store.drop()
    assert dropped == ["ops_repro_qdrant"]
    assert store.name == "qdrant"  # rows still name the published class
    with pytest.raises(TypeError):
        published_at(types.SimpleNamespace(name="x"), "ops_repro_x")

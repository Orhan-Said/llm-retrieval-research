"""The server stores of store_ops driven against fakes: what they send to Postgres and
Qdrant, and how Qdrant's level-4 telemetry is read, without either server running."""

import contextlib
import types

import numpy as np
import pytest
from next_store_ops_toy import toy_meta, unit
from qdrant_client import models

from lrr.next.store_ops import pg_store, qdrant_store
from lrr.next.store_ops.pg_store import MetaPgvector, pg_environment
from lrr.next.store_ops.qdrant_store import MetaQdrant, parse_telemetry, path_delta
from lrr.next.store_ops.settings import BY_NAME

SEQ_PLAN = [("Limit  (cost=28.05..28.08 rows=10 width=12)",),
            ("  ->  Sort  (cost=28.05..29.30 rows=500 width=12)",),
            ("        ->  Seq Scan on ops_filter_hnsw  (cost=0.00..17.25 rows=500 width=12)",)]
SETTINGS_ROWS = [("hnsw.ef_search", "40", "40"), ("hnsw.iterative_scan", "strict_order",
                                                  "strict_order")]


class FakeCopy:
    def set_types(self, _types):
        pass

    def write_row(self, _row):
        pass


class FakeConnection:
    def __init__(self):
        self.sent: list[tuple[str, object]] = []

    def _text(self, query):
        return query if isinstance(query, str) else query.as_string(None)

    def execute(self, query, params=None, *, prepare=None):
        text = self._text(query)
        self.sent.append((text, prepare))
        rows = (SEQ_PLAN if text.startswith("EXPLAIN") else
                SETTINGS_ROWS if "pg_settings" in text else
                [(7,), (3,)] if text.startswith("SELECT id") else [("17.6",)])
        return types.SimpleNamespace(fetchall=lambda: rows, fetchone=lambda: rows[0])

    @contextlib.contextmanager
    def cursor(self):
        connection = self

        class Cursor:
            @contextlib.contextmanager
            def copy(self, query):
                connection.sent.append((connection._text(query), None))
                yield FakeCopy()

            def executemany(self, query, _rows):
                connection.sent.append((connection._text(query), None))

        yield Cursor()

    @contextlib.contextmanager
    def transaction(self):
        yield


@pytest.fixture
def connection(monkeypatch):
    fake = FakeConnection()
    monkeypatch.setattr(pg_store.psycopg, "connect", lambda *a, **k: fake)
    monkeypatch.setattr(pg_store, "register_vector", lambda _db: None)
    return fake


def texts(fake: FakeConnection) -> list[str]:
    return [text for text, _ in fake.sent]


def hnsw_store(connection, table="ops_filter_hnsw", btree=False):
    store = MetaPgvector(table, indexed=True, btree=btree)
    connection.sent.clear()
    return store


def test_pgvector_variants_send_their_settings(connection):
    store = hnsw_store(connection)
    probe = np.ones(3, dtype=np.float32)
    store.use_variant("off", BY_NAME["scope10"], probe, 10)
    assert connection.sent == [
        ("SET hnsw.ef_search = 40", None), ("SET hnsw.iterative_scan = off", None),
        ("SET hnsw.max_scan_tuples = 20000", None), ("SET enable_seqscan = on", None),
        ("SET enable_bitmapscan = on", None),
        ('EXPLAIN SELECT id FROM "ops_filter_hnsw" WHERE division < 40 '
         'ORDER BY embedding <#> %s LIMIT 10', False)]
    for variant, expected in (("relaxed", "SET hnsw.iterative_scan = relaxed_order"),
                              ("strict-tuples100k", "SET hnsw.max_scan_tuples = 100000"),
                              ("strict-ef200", "SET hnsw.ef_search = 200")):
        connection.sent.clear()
        store.use_variant(variant, BY_NAME["scope10"], probe, 10)
        assert expected in texts(connection)
    connection.sent.clear()
    store.use_variant("off-forced", None, probe, 10)
    assert texts(connection)[3:5] == ["SET enable_seqscan = off", "SET enable_bitmapscan = off"]
    assert texts(connection)[5] == ('EXPLAIN SELECT id FROM "ops_filter_hnsw" '
                                    'ORDER BY embedding <#> %s LIMIT 10')
    # the plan is kept, and the index is not used in it
    assert store.plans["off-forced/none"]["uses_hnsw"] is False


def test_pgvector_search_resends_settings_only_when_the_variant_changes(connection):
    store = hnsw_store(connection)
    probe = np.ones(3, dtype=np.float32)
    store.use_variant("strict", BY_NAME["type1"], probe, 10)
    connection.sent.clear()
    store.search(probe, 10, "strict", BY_NAME["type1"])
    assert texts(connection) == [
        'SELECT id FROM "ops_filter_hnsw" WHERE type = \'incident\' AND severity = \'SEV1\' '
        "AND year = 2023 ORDER BY embedding <#> %s LIMIT 10"]
    connection.sent.clear()
    store.search(probe, 10, "relaxed", None)
    assert texts(connection)[1] == "SET hnsw.iterative_scan = relaxed_order"


def build(store):
    ids = np.arange(4)
    store.build(ids, unit(4, 3, 1), toy_meta(1).take(ids))


def test_pgvector_btree_tables_alone_get_btrees(connection):
    store = hnsw_store(connection, "ops_filter_hnsw_btree", btree=True)
    build(store)
    created = [text for text in texts(connection) if text.startswith("CREATE INDEX")]
    assert created == [
        'CREATE INDEX "ops_filter_hnsw_btree_hnsw" ON "ops_filter_hnsw_btree" '
        "USING hnsw (embedding vector_ip_ops)",
        'CREATE INDEX "ops_filter_hnsw_btree_division" ON "ops_filter_hnsw_btree" (division)',
        'CREATE INDEX "ops_filter_hnsw_btree_type" ON "ops_filter_hnsw_btree" (type)',
        'CREATE INDEX "ops_filter_hnsw_btree_year" ON "ops_filter_hnsw_btree" (year)']
    plain = hnsw_store(connection, "ops_filter_hnsw")
    build(plain)
    assert [text for text in texts(connection) if text.startswith("CREATE INDEX")] == [
        'CREATE INDEX "ops_filter_hnsw_hnsw" ON "ops_filter_hnsw" '
        "USING hnsw (embedding vector_ip_ops)"]


def test_pgvector_build_ends_with_vacuum_and_checkpoint(connection):
    store = MetaPgvector("ops_filter_seq", indexed=False, btree=False)
    connection.sent.clear()
    build(store)
    assert texts(connection)[0] == (
        'CREATE TABLE "ops_filter_seq" (id int PRIMARY KEY, embedding vector(3), '
        "division int, type text, severity text, year int)")
    assert texts(connection)[-2:] == ['VACUUM (ANALYZE) "ops_filter_seq"', "CHECKPOINT"]


def test_pgvector_refuses_a_published_table(connection):
    with pytest.raises(ValueError):
        MetaPgvector("pgvector_hnsw", indexed=True, btree=False)


def test_pgvector_environment_casts_a_vector_first(connection):
    env = pg_environment(pg_store.psycopg.connect())
    sent = texts(connection)
    assert sent.index("SELECT '[1]'::vector") < next(
        i for i, text in enumerate(sent) if "pg_settings" in text)
    assert env["hnsw_settings"] == [
        {"name": "hnsw.ef_search", "setting": "40", "boot_val": "40"},
        {"name": "hnsw.iterative_scan", "setting": "strict_order", "boot_val": "strict_order"}]


class FakeQdrant:
    def __init__(self, **_kwargs):
        self.calls: list[tuple] = []

    def create_collection(self, name, **kwargs):
        self.calls.append(("create_collection", name, kwargs.get("hnsw_config")))

    def create_payload_index(self, name, field_name, field_schema, wait=True):
        self.calls.append(("create_payload_index", field_name, field_schema))

    def upload_collection(self, name, vectors, ids, payload, batch_size, wait):
        self.calls.append(("upload_collection", list(ids), next(iter(payload))))

    def get_collection(self, _name):
        return types.SimpleNamespace(status="green", indexed_vectors_count=0)


@pytest.fixture
def qdrant(monkeypatch):
    monkeypatch.setattr(qdrant_store, "QdrantClient", FakeQdrant)
    monkeypatch.setattr(qdrant_store, "GREEN_HOLD_S", 0.0)


def test_qdrant_creates_payload_indexes_before_upload(qdrant):
    store = MetaQdrant("ops_filter_indexed", payload_index=True)
    ids = np.array([3, 1])
    store.build(ids, unit(2, 4, 1), toy_meta(1).take(ids))
    calls = store.client.calls
    assert [call[0] for call in calls] == ["create_collection"] + [
        "create_payload_index"] * 4 + ["upload_collection"]
    integer = models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER, lookup=True,
                                        range=True)
    assert [(call[1], call[2]) for call in calls[1:5]] == [
        ("type", models.PayloadSchemaType.KEYWORD), ("severity", models.PayloadSchemaType.KEYWORD),
        ("division", integer), ("year", integer)]
    assert calls[5][1] == [3, 1]
    assert calls[5][2] == {"division": 1, "type": "person", "severity": "", "year": 0}


def test_qdrant_full_scan_threshold_is_set_on_the_collection(qdrant):
    store = MetaQdrant("ops_filter_fst1000", payload_index=True, full_scan_threshold=1000)
    ids = np.array([0])
    store.build(ids, unit(1, 4, 1), toy_meta(1).take(ids))
    assert store.client.calls[0][2] == models.HnswConfigDiff(full_scan_threshold=1000)


def level4(segments: dict[str, dict]) -> dict:
    listed = [{"info": {"uuid": uuid, "num_points": 50},
               "vector_index_searches": [{"index_name": "", **counters}]}
              for uuid, counters in segments.items()]
    other = {"id": "qdrant", "shards": [{"local": {"segments": []}}]}
    mine = {"id": "ops_filter_indexed", "shards": [{"local": {"segments": listed}}]}
    return {"result": {"collections": {"collections": [other, mine]}}}


def test_telemetry_paths_from_level_four_with_omitted_zeros():
    before = parse_telemetry(level4({"a": {"filtered_plain": {"count": 10}}, "b": {}}),
                             "ops_filter_indexed")
    after = parse_telemetry(level4({
        "a": {"filtered_plain": {"count": 100}},
        "b": {"filtered_plain": {"count": 70}, "filtered_large_cardinality": {"count": 20}}}),
        "ops_filter_indexed")
    assert before["a"]["num_points"] == 50
    assert path_delta(before, after, 90) == {
        "filtered_plain": 160, "filtered_small_cardinality": 0,
        "filtered_large_cardinality": 20, "filtered_acorn": 0, "filtered_exact": 0,
        "segments": 2, "cover": 1.0, "status": "ok"}


def test_telemetry_paths_unknown_when_a_segment_was_replaced():
    before = parse_telemetry(level4({"a": {}, "b": {}}), "ops_filter_indexed")
    after = parse_telemetry(level4({"a": {}, "c": {}}), "ops_filter_indexed")
    assert path_delta(before, after, 90)["status"] == "unknown"


def test_telemetry_of_a_missing_collection_is_refused():
    with pytest.raises(KeyError):
        parse_telemetry(level4({}), "ops_never_made")

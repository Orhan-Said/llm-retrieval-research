"""The pg_bm25 stores driven against a fake connection: what they send to the two
servers, how they treat zero scores, and which settings they switch."""

import numpy as np
import pytest
from next_pg_bm25_toy import FakeConnection, toy_inputs, toy_query
from toy import fake_embed

from lrr.bench.steps import StoreSteps
from lrr.next.pg_bm25 import pg, reference, stores_hybrid, stores_lexical, stores_split
from lrr.next.pg_bm25.settings import TEXTSEARCH_CONFIG
from lrr.retrieval import methods


@pytest.fixture
def connections(monkeypatch):
    opened = []

    def connect(dsn, **kwargs):
        conn = FakeConnection(answer=lambda text: [(4, -1.5), (9, 0.0)]
                              if text.startswith("SELECT id, body <@>") else [])
        opened.append((dsn, kwargs, conn))
        return conn

    monkeypatch.setattr(pg.psycopg, "connect", connect)
    monkeypatch.setattr(pg, "register_vector", lambda _db: None)
    return opened


def test_the_textsearch_build_creates_the_primary_bm25_index(connections):
    store = stores_lexical.TextsearchStore("pg_textsearch", TEXTSEARCH_CONFIG, "text",
                                           1.2, 0.75, ("question", "terms"))
    store.build(toy_inputs())
    sent = connections[0][2].texts()
    assert ('CREATE INDEX "pgbm25_pg_textsearch_bm25" ON "pgbm25_pg_textsearch" USING bm25 '
            "(body) WITH (text_config = 'public.pgbm25_english_nostop', k1 = 1.2, b = 0.75)"
            in sent)
    assert 'COPY "pgbm25_pg_textsearch" (id, body) FROM STDIN' in sent
    assert len(connections[0][2].copied) == 4


def test_zero_scores_from_a_sequential_plan_are_dropped_and_counted(connections):
    store = stores_lexical.TextsearchStore("pg_textsearch", TEXTSEARCH_CONFIG, "text",
                                           1.2, 0.75, ("question", "terms"))
    ranking = store.rank(toy_query("kiwi"), 30, "question")
    assert ranking.hits == ((4, -1.5),)
    assert ranking.zero_dropped == 1
    assert store.search(toy_query("kiwi"), 30, "question") == [4]
    _, params, prepare = connections[0][2].sent[-1]
    assert params == {"q": "kiwi"}
    assert prepare is False


def test_the_published_postgres_store_is_reached_on_the_textsearch_server(connections):
    store = stores_lexical.FtsRerun()
    assert [dsn for dsn, _, _ in connections] != []
    assert all("port=55433" in dsn and "port=55432" not in dsn for dsn, _, _ in connections)
    assert all(kwargs["prepare_threshold"] is None for _, kwargs, _ in connections)
    assert all("search_path=pgbm25,public" in kwargs["options"] for _, kwargs, _ in connections)
    conn = connections[0][2]
    conn.sent.clear()
    store.search(toy_query("Which project owns kiwi?"), 30, "ts_rank")
    assert conn.sent == [('SELECT id FROM "pgbm25"."lexical", to_tsquery(\'english\', %s) q '
                          "WHERE tsv @@ q ORDER BY ts_rank(tsv, q, 1) DESC, id LIMIT 30",
                          ("which | project | owns | kiwi",), None)]
    conn.sent.clear()
    store.search(toy_query("Which project owns kiwi?"), 30, "ts_rank_q")
    assert conn.sent[0][1] == ("Which project owns kiwi?",)
    assert conn.sent[0][2] is False


def test_parallel_workers_are_reset_after_the_par2_variant(connections):
    store = stores_hybrid.PgHybrid("paradedb-hybrid", "paradedb", hnsw=False)
    conn = connections[0][2]
    probe = toy_query("kiwi")
    conn.sent.clear()
    store.use_variant("question-par2", probe, 30)
    assert conn.texts()[0] == "SET max_parallel_workers_per_gather = 2"
    conn.sent.clear()
    store.use_variant("question", probe, 30)
    assert conn.texts()[0] == "RESET max_parallel_workers_per_gather"
    assert conn.texts()[1].startswith("EXPLAIN WITH lex AS")


def test_the_hnsw_variants_set_ef_search(connections):
    store = stores_hybrid.PgHybrid("pg_textsearch-hybrid-hnsw", "textsearch", hnsw=True)
    assert store.variants == ("question-ef40", "question-ef1000")
    conn = connections[0][2]
    conn.sent.clear()
    store.use_variant("question-ef1000", toy_query("kiwi"), 30)
    assert conn.texts()[0] == "SET hnsw.ef_search = 1000"


def test_settling_waits_for_twelve_quiet_seconds_on_a_fake_clock():
    now = [0.0]
    waited = stores_lexical.settle_until_quiet(
        lambda: (3, 1000), 12.0, 180.0, 1.0, clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert waited == 12.0
    readings = iter([(3, 1000), (2, 900), (2, 900)] + [(2, 900)] * 100)
    now[0] = 0.0
    waited = stores_lexical.settle_until_quiet(
        lambda: next(readings), 12.0, 180.0, 1.0, clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert waited == 13.0


def test_the_study_hybrid_ranks_the_toy_like_the_published_fusion(monkeypatch):
    monkeypatch.setattr(methods, "embed", fake_embed)
    store = stores_hybrid.StudyHybrid()
    store.build(toy_inputs())
    query = toy_query("Which note mentions kiwi?")
    assert store.search(query, 30, "terms") == [1, 0, 2, 3]
    assert store.parts(query, "terms") == ([1, 0], [1, 0, 2, 3], 0)


def test_every_new_store_follows_the_benchmark_steps():
    for cls in (stores_lexical.SqliteRerun, stores_lexical.FtsRerun,
                stores_lexical.TextsearchStore, stores_lexical.ParadedbStore,
                stores_split.SplitFts, stores_hybrid.StudyHybrid, stores_hybrid.PgHybrid,
                reference.ReferenceBm25, reference.LuceneHybrid):
        assert issubclass(cls, StoreSteps), cls


def test_the_reference_store_ranks_with_lucene_idf_and_drops_stop_tokens():
    store = reference.ReferenceBm25()
    store.build(toy_inputs())
    hits = store.rank(toy_query("kiwi"), 30, "lucene-idf").hits
    assert [i for i, _ in hits] == [1, 0]
    assert store.rank(toy_query("papaya"), 30, "lucene-idf").hits == ()
    fused = reference.LuceneHybrid()
    fused.build(toy_inputs())
    vector = fake_embed(["kiwi"])[0]
    assert np.allclose(vector, [1, 0, 0, 0])
    assert fused.search(toy_query("kiwi"), 30, "terms") == [1, 0, 2, 3]


def test_the_published_postgres_store_reports_its_gin_index_as_the_index(monkeypatch):
    def answer(text):
        return [(155648,)] if "pg_relation_size('lexical_gin'" in text else []

    monkeypatch.setattr(pg.psycopg, "connect", lambda *_a, **_k: FakeConnection(answer))
    info = stores_lexical.FtsRerun().info()
    assert (info["gin_index_bytes"], info["index_bytes"]) == (155648, 155648)


def test_the_in_process_hybrids_keep_every_fused_chunk_as_the_published_hybrid(monkeypatch):
    # The fused list holds up to 60 chunks; notes are ranked over all of them, so k
    # (the keyword depth) must not cut it, as it does not cut the one-statement hybrids.
    monkeypatch.setattr(methods, "embed", fake_embed)
    study = stores_hybrid.StudyHybrid()
    study.build(toy_inputs())
    assert study.rank(toy_query("Which note mentions kiwi?"), 2, "terms").ids == [1, 0, 2, 3]
    lucene = reference.LuceneHybrid()
    lucene.build(toy_inputs())
    assert lucene.search(toy_query("kiwi"), 2, "terms") == [1, 0, 2, 3]
    assert lucene.parts(toy_query("kiwi"), "terms") == ([1, 0], [1, 0, 2, 3], 0)


def test_a_postgres_hybrids_parts_count_the_zero_rows_the_statement_drops(connections):
    store = stores_hybrid.PgHybrid("pg_textsearch-hybrid", "textsearch", hnsw=False)
    assert store.parts(toy_query("kiwi"), "question") == ([4], [], 1)

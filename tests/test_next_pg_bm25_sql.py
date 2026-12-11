"""The SQL the pg_bm25 stores send, rendered to text, and the fusion rule it encodes."""

from next_pg_bm25_toy import FakeConnection, toy_query
from psycopg import sql

from lrr.next.pg_bm25 import pg, stores_hybrid
from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.pg import Server
from lrr.retrieval import methods

T = "pgbm25_pg_textsearch_hybrid"
IX = "pgbm25_pg_textsearch_hybrid_bm25"
LEXICAL = sql.Identifier("pgbm25", "lexical")


def text(composed) -> str:
    return composed.as_string(None)


def test_table_and_index_names_follow_the_store_name():
    assert q.table_name("pg_textsearch-k0.9-b0.4") == "pgbm25_pg_textsearch_k0_9_b0_4"
    assert q.index_name("pgbm25_paradedb", "bm25") == "pgbm25_paradedb_bm25"


def test_keyword_statements():
    assert text(q.textsearch_rank("pgbm25_pg_textsearch", "pgbm25_pg_textsearch_bm25", 30)) == (
        "SELECT id, body <@> to_bm25query(%(q)s, 'pgbm25_pg_textsearch_bm25') AS s "
        'FROM "pgbm25_pg_textsearch" '
        "ORDER BY body <@> to_bm25query(%(q)s, 'pgbm25_pg_textsearch_bm25'), id LIMIT 30")
    assert text(q.paradedb_rank("pgbm25_paradedb", 30)) == (
        'SELECT id, pdb.score(id) AS s FROM "pgbm25_paradedb" WHERE body ||| %(q)s '
        "ORDER BY pdb.score(id) DESC, id LIMIT 30")
    assert text(q.ts_rank_question(LEXICAL, 30, cd=False)) == (
        'SELECT id, ts_rank(tsv, q, 1) AS s FROM "pgbm25"."lexical", '
        "CAST(replace(plainto_tsquery('english', %s)::text, '&', '|') AS tsquery) q "
        "WHERE tsv @@ q ORDER BY ts_rank(tsv, q, 1) DESC, id LIMIT 30")
    assert text(q.ts_rank_terms(LEXICAL, 30, cd=True)) == (
        'SELECT id, ts_rank_cd(tsv, q, 1) AS s FROM "pgbm25"."lexical", '
        "to_tsquery('english', %s) q "
        "WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q, 1) DESC, id LIMIT 30")
    assert text(q.ts_rank_column("pgbm25_postgres_fts_split", "tsv_fts5tok", "simple", 30)) == (
        'SELECT id, ts_rank("tsv_fts5tok", q, 1) AS s FROM "pgbm25_postgres_fts_split", '
        "to_tsquery('simple', %s) q "
        'WHERE "tsv_fts5tok" @@ q ORDER BY ts_rank("tsv_fts5tok", q, 1) DESC, id LIMIT 30')


EXACT_TEXTSEARCH = (
    "WITH lex AS (SELECT id, row_number() OVER (ORDER BY s, id) AS r FROM ("
    f"SELECT id, body <@> to_bm25query(%(q)s, '{IX}') AS s FROM \"{T}\" "
    f"ORDER BY body <@> to_bm25query(%(q)s, '{IX}'), id LIMIT 30) a WHERE s <> 0), "
    "vec AS (SELECT id, row_number() OVER (ORDER BY d, id) AS r FROM ("
    f"SELECT id, embedding <#> %(v)s AS d FROM \"{T}\" "
    "ORDER BY embedding <#> %(v)s, id LIMIT 30) b) "
    "SELECT id, sum(1.0::float8 / (60 + r)) AS rrf "
    "FROM (SELECT * FROM lex UNION ALL SELECT * FROM vec) u "
    "GROUP BY id ORDER BY rrf DESC, id")


def test_one_statement_hybrid_with_an_exact_and_an_hnsw_vector_part():
    assert text(q.hybrid_textsearch(T, IX, 30, 60, exact=True)) == EXACT_TEXTSEARCH
    hnsw = text(q.hybrid_textsearch(T, IX, 30, 60, exact=False))
    assert "ORDER BY embedding <#> %(v)s LIMIT 30) b" in hnsw
    assert hnsw == EXACT_TEXTSEARCH.replace("embedding <#> %(v)s, id LIMIT", "embedding <#> "
                                            "%(v)s LIMIT")
    assert text(q.hybrid_paradedb("pgbm25_paradedb_hybrid", 30, 60, exact=True)) == (
        "WITH lex AS (SELECT id, row_number() OVER (ORDER BY s DESC, id) AS r FROM ("
        'SELECT id, pdb.score(id) AS s FROM "pgbm25_paradedb_hybrid" WHERE body ||| %(q)s '
        "ORDER BY pdb.score(id) DESC, id LIMIT 30) a), "
        "vec AS (SELECT id, row_number() OVER (ORDER BY d, id) AS r FROM ("
        'SELECT id, embedding <#> %(v)s AS d FROM "pgbm25_paradedb_hybrid" '
        "ORDER BY embedding <#> %(v)s, id LIMIT 30) b) "
        "SELECT id, sum(1.0::float8 / (60 + r)) AS rrf "
        "FROM (SELECT * FROM lex UNION ALL SELECT * FROM vec) u "
        "GROUP BY id ORDER BY rrf DESC, id")
    assert text(q.vector_rank(T, 30, exact=True)) == (
        f'SELECT id, embedding <#> %(v)s AS d FROM "{T}" ORDER BY embedding <#> %(v)s, id '
        "LIMIT 30")


def test_the_hybrid_stores_send_the_studys_pool_and_fusion_constant(monkeypatch):
    # methods.rrf sums 1 / (60 + rank) over 30 chunks of each list; the statement a
    # PgHybrid store sends must carry the same two numbers, from the study's constants.
    assert (methods.POOL, methods.RRF_K) == (30, 60)
    monkeypatch.setattr(pg.psycopg, "connect", lambda *_a, **_k: FakeConnection())
    monkeypatch.setattr(pg, "register_vector", lambda _db: None)
    hybrids: tuple[tuple[str, Server], ...] = (("pg_textsearch-hybrid", "textsearch"),
                                               ("paradedb-hybrid", "paradedb"))
    for name, server in hybrids:
        store = stores_hybrid.PgHybrid(name, server, hnsw=False)
        statement, params = store.statement(toy_query("kiwi"), 30, "question")
        sent = text(statement)
        assert "SELECT id, sum(1.0::float8 / (60 + r)) AS rrf" in sent
        assert sent.count("LIMIT 30)") == 2
        assert sent.endswith("GROUP BY id ORDER BY rrf DESC, id")
        assert params["q"] == "kiwi"


def test_the_no_stop_configuration_and_the_clean_up():
    assert [text(s) for s in q.nostop_config()] == [
        "CREATE TEXT SEARCH DICTIONARY public.pgbm25_english_stem_nostop "
        "(TEMPLATE = snowball, Language = english)",
        "CREATE TEXT SEARCH CONFIGURATION public.pgbm25_english_nostop (COPY = english)",
        "ALTER TEXT SEARCH CONFIGURATION public.pgbm25_english_nostop "
        "ALTER MAPPING REPLACE english_stem WITH public.pgbm25_english_stem_nostop"]
    assert [text(s) for s in q.drop_all(["pgbm25_a", "pgbm25_b"])] == [
        'DROP TABLE IF EXISTS "pgbm25_a"', 'DROP TABLE IF EXISTS "pgbm25_b"',
        "DROP SCHEMA IF EXISTS pgbm25 CASCADE",
        "DROP TEXT SEARCH CONFIGURATION IF EXISTS public.pgbm25_english_nostop",
        "DROP TEXT SEARCH DICTIONARY IF EXISTS public.pgbm25_english_stem_nostop"]
    try:
        q.drop_all(["lexical"])
    except ValueError as error:
        assert "pgbm25" in str(error)
    else:
        raise AssertionError("a table outside the follow-up's names was not refused")

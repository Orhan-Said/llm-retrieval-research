"""The SQL of the follow-up, as pure builders of `psycopg.sql.Composed`.

Identifiers, index names and the pool are written into the statement; the query text
and the query vector are parameters. LIMIT is written in, as the published pgvector
store writes it, so the planner sees it. Every ORDER BY breaks ties by the smaller
chunk id, as every other engine in the study does.
"""

from __future__ import annotations

import re

from psycopg import sql

from lrr.next.pg_bm25.settings import NOSTOP_DICTIONARY, PREFIX, TEXTSEARCH_CONFIG

Table = str | sql.Composable


def table_name(store: str) -> str:
    """public.pgbm25_<store>, with hyphens and dots replaced by '_'."""
    return f"{PREFIX}_{re.sub(r'[-.]', '_', store)}"


def index_name(table: str, kind: str) -> str:
    return f"{table}_{kind}"


def _t(table: Table) -> sql.Composable:
    return sql.Identifier(table) if isinstance(table, str) else table


def textsearch_rank(table: Table, index: str, k: int) -> sql.Composed:
    """pg_textsearch's BM25 (`<@>` gives the negated score, so ascending is best)."""
    score = sql.SQL("body <@> to_bm25query(%(q)s, {})").format(sql.Literal(index))
    return sql.SQL("SELECT id, {s} AS s FROM {t} ORDER BY {s}, id LIMIT {k}").format(
        s=score, t=_t(table), k=sql.Literal(k))


def paradedb_rank(table: Table, k: int) -> sql.Composed:
    """ParadeDB's BM25 over the words of the query (`|||` matches any of them)."""
    return sql.SQL("SELECT id, pdb.score(id) AS s FROM {t} WHERE body ||| %(q)s "
                   "ORDER BY pdb.score(id) DESC, id LIMIT {k}").format(
        t=_t(table), k=sql.Literal(k))


def _ts_rank(table: Table, k: int, cd: bool, source: sql.Composable) -> sql.Composed:
    rank = sql.SQL("ts_rank_cd" if cd else "ts_rank")
    return sql.SQL("SELECT id, {f}(tsv, q, 1) AS s FROM {t}, {src} q WHERE tsv @@ q "
                   "ORDER BY {f}(tsv, q, 1) DESC, id LIMIT {k}").format(
        f=rank, t=_t(table), src=source, k=sql.Literal(k))


def ts_rank_terms(table: Table, k: int, cd: bool) -> sql.Composed:
    """The published statement (lrr.bench.lexical.PostgresFts.query) with its score."""
    return _ts_rank(table, k, cd, sql.SQL("to_tsquery('english', %s)"))


def ts_rank_question(table: Table, k: int, cd: bool) -> sql.Composed:
    """The question parsed by the server, its words joined by OR as the study's query
    joins them. A `::tsquery q` cast is a syntax error in this FROM clause; CAST is not."""
    return _ts_rank(table, k, cd, sql.SQL(
        "CAST(replace(plainto_tsquery('english', %s)::text, '&', '|') AS tsquery)"))


def ts_rank_column(table: Table, column: str, config: str, k: int) -> sql.Composed:
    """ts_rank over one of several tsvector columns, normalised by length (1) as published."""
    c = sql.Identifier(column)
    return sql.SQL("SELECT id, ts_rank({c}, q, 1) AS s FROM {t}, to_tsquery({cfg}, %s) q "
                   "WHERE {c} @@ q ORDER BY ts_rank({c}, q, 1) DESC, id LIMIT {k}").format(
        c=c, t=_t(table), cfg=sql.Literal(config), k=sql.Literal(k))


def vector_rank(table: Table, pool: int, exact: bool) -> sql.Composed:
    """The vector part. The id tie-break stops pgvector from using an HNSW index, so the
    approximate variants leave it out."""
    tie = sql.SQL(", id") if exact else sql.SQL("")
    return sql.SQL("SELECT id, embedding <#> %(v)s AS d FROM {t} "
                   "ORDER BY embedding <#> %(v)s{tie} LIMIT {k}").format(
        t=_t(table), tie=tie, k=sql.Literal(pool))


def _fuse(lexical: sql.Composable, table: Table, pool: int, rrf_k: int,
          exact: bool) -> sql.Composed:
    return sql.SQL(
        "WITH lex AS ({lex}), "
        "vec AS (SELECT id, row_number() OVER (ORDER BY d, id) AS r FROM ({vec}) b) "
        "SELECT id, sum(1.0::float8 / ({rrf} + r)) AS rrf "
        "FROM (SELECT * FROM lex UNION ALL SELECT * FROM vec) u "
        "GROUP BY id ORDER BY rrf DESC, id").format(
        lex=lexical, vec=vector_rank(table, pool, exact), rrf=sql.Literal(rrf_k))


def hybrid_textsearch(table: Table, index: str, pool: int, rrf_k: int,
                      exact: bool) -> sql.Composed:
    """pg_textsearch BM25 and pgvector fused by reciprocal rank in one statement. Zero
    scores (rows a sequential plan returns although they do not match) are dropped
    before the ranks are counted."""
    lexical = sql.SQL("SELECT id, row_number() OVER (ORDER BY s, id) AS r FROM ({inner}) a "
                      "WHERE s <> 0").format(inner=textsearch_rank(table, index, pool))
    return _fuse(lexical, table, pool, rrf_k, exact)


def hybrid_paradedb(table: Table, pool: int, rrf_k: int, exact: bool) -> sql.Composed:
    lexical = sql.SQL("SELECT id, row_number() OVER (ORDER BY s DESC, id) AS r "
                      "FROM ({inner}) a").format(inner=paradedb_rank(table, pool))
    return _fuse(lexical, table, pool, rrf_k, exact)


def nostop_config() -> list[sql.Composed]:
    """The english configuration with a snowball english dictionary that has no stop
    words, because FTS5 removes none."""
    dictionary, config = sql.SQL(NOSTOP_DICTIONARY), sql.SQL(TEXTSEARCH_CONFIG)
    return [sql.SQL("CREATE TEXT SEARCH DICTIONARY {} (TEMPLATE = snowball, Language = english)")
            .format(dictionary),
            sql.SQL("CREATE TEXT SEARCH CONFIGURATION {} (COPY = english)").format(config),
            sql.SQL("ALTER TEXT SEARCH CONFIGURATION {} ALTER MAPPING REPLACE english_stem "
                    "WITH {}").format(config, dictionary)]


def drop_all(tables: list[str]) -> list[sql.Composed]:
    """Drop every object of the follow-up. A table without the prefix is refused, so a
    listing gone wrong cannot drop another experiment's table."""
    foreign = [t for t in tables if not t.startswith(f"{PREFIX}_")]
    if foreign:
        raise ValueError(f"refusing to drop {foreign}: not a {PREFIX} table")
    return [*(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(t)) for t in tables),
            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.SQL(PREFIX)),
            sql.SQL("DROP TEXT SEARCH CONFIGURATION IF EXISTS {}").format(
                sql.SQL(TEXTSEARCH_CONFIG)),
            sql.SQL("DROP TEXT SEARCH DICTIONARY IF EXISTS {}").format(
                sql.SQL(NOSTOP_DICTIONARY))]


LIST_TABLES = ("SELECT tablename FROM pg_tables WHERE schemaname = 'public' "
               "AND tablename LIKE 'pgbm25\\_%' ORDER BY tablename")

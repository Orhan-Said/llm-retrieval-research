"""Connections to the two Postgres servers of this follow-up, what they report about
themselves, and the clean-up of every object the follow-up created.

Only ports 55433 (pg_textsearch) and 55434 (ParadeDB) are reached; the published
server on 55432 is never connected to. Statements are planned per query: the
connection never prepares one (`prepare_threshold=None`), since psycopg would otherwise
prepare a statement on the server from its sixth execution and a timed store would
switch plans part way through a pass.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Literal

import psycopg
from pgvector.psycopg import register_vector

from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.settings import (
    DATABASE,
    DEFAULT_PASSWORD,
    HOST,
    LOCK_KEY,
    PASSWORD_ENV,
    PINNED,
    PORTS,
    USER,
)

Server = Literal["textsearch", "paradedb"]
SERVERS: tuple[Server, ...] = ("textsearch", "paradedb")
# Server settings recorded on every build row (the two servers are tuned apart).
SETTINGS = ("shared_buffers", "work_mem", "effective_cache_size", "maintenance_work_mem",
            "max_parallel_workers_per_gather", "max_parallel_workers", "max_worker_processes")
EXTENSIONS = {"textsearch": ("pg_textsearch", "vector"), "paradedb": ("pg_search", "vector")}


def dsn(server: Server, environ: Mapping[str, str] = os.environ) -> str:
    password = environ.get(PASSWORD_ENV) or DEFAULT_PASSWORD
    return (f"host={HOST} port={PORTS[server]} dbname={DATABASE} user={USER} "
            f"password={password}")


def connect(server: Server, *, vectors: bool = False,
            options: str = "") -> psycopg.Connection:
    conn = psycopg.connect(dsn(server), autocommit=True, prepare_threshold=None,
                           options=options)
    if vectors:
        register_vector(conn)
    return conn


@contextmanager
def exclusive(open_: Callable[[Server], Any] = connect) -> Iterator[None]:
    """Hold the follow-up's advisory lock on both servers while the body runs, or stop
    at once if another command holds it. Closing a connection ends its session and
    releases the lock, so a command that dies leaves nothing held."""
    held: list[Any] = []
    try:
        for server in SERVERS:
            conn = open_(server)
            held.append(conn)
            row = conn.execute("SELECT pg_try_advisory_lock(%s)", (LOCK_KEY,)).fetchone()
            if not (row and row[0]):
                raise SystemExit(f"another pg_bm25 command holds the {server} server: the "
                                 "commands of this follow-up run one at a time")
        yield
    finally:
        for conn in held:
            conn.close()


def facts(conn: psycopg.Connection, server: Server) -> dict:
    """The server's version, its extensions' versions and its settings, as it reports
    them now, beside the versions the design was checked against."""
    version = conn.execute("SHOW server_version").fetchone()
    found = dict(conn.execute("SELECT extname, extversion FROM pg_extension "
                              "WHERE extname = ANY(%s)", (list(EXTENSIONS[server]),)).fetchall())
    # reset_val is the server's value, not one a variant set in this session; the unit
    # is kept apart because pg_settings counts some settings in blocks of 8kB.
    settings = dict(conn.execute("SELECT name, reset_val || ' ' || coalesce(unit, '') "
                                 "FROM pg_settings WHERE name = ANY(%s)",
                                 (list(SETTINGS),)).fetchall())
    reported = {"server": str(version[0]).split()[0] if version else None,
                **{name: found.get(name) for name in EXTENSIONS[server]}}
    return {"server_name": server, "versions": reported, "pinned": PINNED[server],
            "versions_match": reported == PINNED[server], "settings": settings}


def drop_everything(conn: psycopg.Connection) -> list[str]:
    """Drop every pgbm25 table, the schema and the text search objects. Returns the
    tables dropped."""
    tables = [str(row[0]) for row in conn.execute(q.LIST_TABLES).fetchall()]
    for statement in q.drop_all(tables):
        conn.execute(statement)
    return tables

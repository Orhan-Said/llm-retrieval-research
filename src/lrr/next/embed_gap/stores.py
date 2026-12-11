"""The probe's vector stores under names of their own, and the checks around them.

The published benchmark's tables and collections live in the same servers. The probe
builds its own under the prefix `gap_` (the store's `name` is unchanged, so rows
read like the published ones), refuses to start while other services of the project
run beside postgres and qdrant, records the server settings a result depends on
(docker-compose.yml is outside the code digest), and checks at the end that every
table and collection it did not create still holds the rows it held at the start.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import psycopg
from psycopg import sql
from qdrant_client import QdrantClient

from lrr.bench.data import POSTGRES, QDRANT
from lrr.bench.stores_server import PgvectorStore, QdrantStore
from lrr.corpus import ROOT
from lrr.next.embed_gap.settings import ALLOWED_SERVICES, PUBLISHED_RELATIONS, TABLE_PREFIX

PG_SETTINGS = ("shared_buffers", "maintenance_work_mem", "max_parallel_maintenance_workers",
               "effective_cache_size")
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.yml")]


def is_mine(name: str) -> bool:
    return name.startswith(TABLE_PREFIX)


class GapPgvector(PgvectorStore):
    """PgvectorStore whose table and index carry the `gap_` prefix."""

    def __init__(self, indexed: bool, m: int = 0, ef_construction: int = 0) -> None:
        super().__init__(indexed, m, ef_construction)
        stem = TABLE_PREFIX + self.name.replace("-", "_")
        self.table = sql.Identifier(stem)
        self.index = sql.Identifier(stem + "_hnsw")


class GapQdrant(QdrantStore):
    """QdrantStore whose collection carries the `gap_` prefix."""

    def __init__(self, forced: bool, segments: int = 0) -> None:
        super().__init__(forced, segments)
        self.collection = TABLE_PREFIX + self.collection


def table_or_collection(store: Any) -> str:
    if isinstance(store, PgvectorStore):
        return store.table.as_string()[1:-1]
    return store.collection


def close(store: Any) -> None:
    """Release the store's connection, so only the store being probed holds one."""
    if isinstance(store, PgvectorStore):
        store.db.close()
    else:
        store.client.close()


def server_settings(store: Any) -> dict:
    """The server facts the recall depends on, for every probe row."""
    if isinstance(store, PgvectorStore):
        db = store.db
        version = db.execute("SHOW server_version").fetchone()
        ext = db.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                         ).fetchone()
        settings = {name: db.execute(sql.SQL("SHOW {}").format(sql.Identifier(name))
                                     ).fetchone() for name in PG_SETTINGS}
        return {"server": "postgres", "server_version": version[0] if version else None,
                "vector_version": ext[0] if ext else None,
                **{name: row[0] if row else None for name, row in settings.items()}}
    info = store.client.info()
    return {"server": "qdrant", "server_version": getattr(info, "version", None)}


def running_services(run: Callable[..., subprocess.CompletedProcess] = subprocess.run
                     ) -> list[str]:
    """The services of docker-compose.yml that are running now."""
    done = run([*COMPOSE, "ps", "--status", "running", "--services"], cwd=ROOT,
               capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"docker compose ps failed: {done.stderr.strip()[:300]}")
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def check_services(services: Sequence[str]) -> None:
    """Refuse to probe beside other services of the project (they share the Docker
    VM's memory), and without the two the probe needs. Nothing is stopped here."""
    extra = sorted(set(services) - set(ALLOWED_SERVICES))
    missing = sorted(set(ALLOWED_SERVICES) - set(services))
    if extra or missing:
        raise RuntimeError(
            "the probe runs with exactly the services postgres and qdrant; "
            + (f"stop {', '.join(extra)} first" if extra else "")
            + ("; " if extra and missing else "")
            + (f"start {', '.join(missing)} first" if missing else ""))


def snapshot() -> dict[str, int]:
    """Rows of every table and points of every collection not named `gap_*`."""
    out: dict[str, int] = {}
    with psycopg.connect(POSTGRES, autocommit=True) as db:
        tables = db.execute("SELECT schemaname, tablename FROM pg_tables WHERE schemaname "
                            "NOT IN ('pg_catalog', 'information_schema')").fetchall()
        for schema, table in tables:
            if is_mine(table):
                continue
            count = db.execute(sql.SQL("SELECT count(*) FROM {}.{}").format(
                sql.Identifier(schema), sql.Identifier(table))).fetchone()
            label = table if schema == "public" else f"{schema}.{table}"
            out[f"postgres/{label}"] = int(count[0]) if count else 0
    client = QdrantClient(**QDRANT, prefer_grpc=True, timeout=120)
    try:
        for found in client.get_collections().collections:
            if not is_mine(found.name):
                out[f"qdrant/{found.name}"] = int(client.count(found.name, exact=True).count)
    finally:
        client.close()
    return out


def _changes(before: Mapping[str, int], after: Mapping[str, int],
             names: Sequence[str]) -> list[str]:
    changes = []
    for name in names:
        if name not in after:
            changes.append(f"{name}: {before[name]} rows before, gone after")
        elif after[name] != before[name]:
            changes.append(f"{name}: {before[name]} rows before, {after[name]} after")
    return changes


def snapshot_changes(before: Mapping[str, int], after: Mapping[str, int]) -> list[str]:
    """What happened to the published tables and collections present at the start."""
    return _changes(before, after, [n for n in sorted(before) if n in PUBLISHED_RELATIONS])


def other_changes(before: Mapping[str, int], after: Mapping[str, int]) -> list[str]:
    """Changes to tables neither published nor made by this probe, for the record only."""
    return _changes(before, after, [n for n in sorted(before) if n not in PUBLISHED_RELATIONS
                                    and not is_mine(n.split("/", 1)[-1])])

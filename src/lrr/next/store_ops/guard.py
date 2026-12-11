"""The check every runner makes as it ends: the tables and collections it did not
create still exist, with the row counts they had when it started.

The two servers hold the published benchmark's tables and collections, and other
follow-ups use them at the same time. Objects of the follow-up whose names start
with `gap_` are left out of the count comparison: that engineer writes to them while
this one runs, so their counts may change without anything here touching them.

The three runners of this package (run_filtered, run_writes, run_concurrency) run one
after another, never at the same time: each counts the others' `ops_` objects as not
its own, so a second runner working beside it makes the check fail at the end. That
is kept on purpose; a looser check could not tell a sibling runner from a mistake.
"""

from __future__ import annotations

import psycopg
from psycopg import sql
from qdrant_client import QdrantClient

from lrr.next.store_ops.settings import OTHERS_PREFIX, POSTGRES, QDRANT


def snapshot() -> dict[str, dict[str, int]]:
    """Row counts of every table in the public schema and points of every collection."""
    with psycopg.connect(POSTGRES, autocommit=True) as db:
        tables = [r[0] for r in db.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'").fetchall()]
        counts = {}
        for table in tables:
            row = db.execute(sql.SQL("SELECT count(*) FROM {}").format(
                sql.Identifier(table))).fetchone()
            counts[table] = int(row[0]) if row else 0
    client = QdrantClient(**QDRANT, prefer_grpc=True, timeout=120)
    points = {c.name: int(client.count(c.name, exact=True).count)
              for c in client.get_collections().collections}
    client.close()
    return {"postgres": counts, "qdrant": points}


def changed(before: dict[str, dict[str, int]], after: dict[str, dict[str, int]],
            own: set[str]) -> list[str]:
    """What went missing or changed among the objects this step did not create."""
    problems = []
    for server, counts in before.items():
        for name, count in sorted(counts.items()):
            if name in own or name.startswith(OTHERS_PREFIX):
                continue
            now = after[server].get(name)
            if now is None:
                problems.append(f"{server} {name}: gone")
            elif now != count:
                problems.append(f"{server} {name}: {count} rows before, {now} after")
    return problems


def check_untouched(before: dict[str, dict[str, int]], own: set[str]) -> dict:
    """Raise if anything this step did not create went missing or changed."""
    problems = changed(before, snapshot(), own)
    if problems:
        raise RuntimeError("objects this step did not create changed: " + "; ".join(problems))
    return {"checked": sum(len(v) for v in before.values()), "own": sorted(own)}

"""The vault's link graph in three places: a Python dict, a SQLite edge table and Neo4j.

Each answers two questions about a note: which notes are one link away in either
direction (`hop1`, what a backlinks pane shows), and which are within two (`hop2`).
All three start from links already parsed out of the Markdown files: parsing is
timed once on its own (`timed_load`), so build time means the same for each.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from lrr.bench import compose
from lrr.bench.data import NEO4J
from lrr.bench.steps import StoreSteps
from lrr.bench.stores_local import tree_bytes
from lrr.bench.stores_server import container_bytes
from lrr.vault.parse import load_vault


@dataclass(frozen=True)
class GraphData:
    root: Path
    titles: list[str]
    edges: list[tuple[str, str]]  # (source, target), one per distinct link


def load_graph(root: Path) -> GraphData:
    vault = load_vault(root)
    edges = [(n.title, t) for n in vault.notes.values() for t in n.links]
    return GraphData(root, sorted(vault.notes), edges)


def timed_load(root: Path) -> tuple[GraphData, float]:
    """The parsed vault and the seconds it took to read and parse every file: the
    cost any of the stores pays before its build when it starts from the files."""
    start = time.perf_counter()
    data = load_graph(root)
    return data, time.perf_counter() - start


def reference(data: GraphData) -> dict[str, set[str]]:
    near: dict[str, set[str]] = {t: set() for t in data.titles}
    for source, target in data.edges:
        near[source].add(target)
        near[target].add(source)
    return near


def two_hops(near: dict[str, set[str]], title: str) -> set[str]:
    out = set(near[title])
    for other in near[title]:
        out |= near[other]
    return out - {title}


class MemoryGraph(StoreSteps):
    """No database: the links kept in a dict, as Obsidian does after reading the
    files. Build time is building the dict from the parsed links; reading and
    parsing the files is `parse_s`, timed once for all three stores."""

    name = "markdown+dict"
    variants = ("hop1", "hop2")

    def __init__(self) -> None:
        self.near: dict[str, set[str]] = {}

    def drop(self) -> None:
        self.near = {}

    def build(self, data: GraphData) -> dict[str, float]:
        self.near = reference(data)
        return {}

    def search(self, title: str, k: int, variant: str) -> list[str]:
        return list(self.near[title] if variant == "hop1" else two_hops(self.near, title))

    def size_bytes(self) -> dict[str, int]:
        return {"allocated": 0, "apparent": 0}

    def info(self) -> dict:
        return {"index": "in memory, rebuilt from the files at start",
                "size_scope": "nothing on disk: the dict lives in memory"}


class SqliteGraph(StoreSteps):
    name = "sqlite-edges"
    variants = ("hop1", "hop2")
    HOP1 = ("SELECT dst FROM edges WHERE src = ?1 UNION SELECT src FROM edges WHERE dst = ?1")
    HOP2 = (f"WITH near(t) AS ({HOP1}) SELECT t FROM near "
            "UNION SELECT dst FROM edges WHERE src IN (SELECT t FROM near) "
            "UNION SELECT src FROM edges WHERE dst IN (SELECT t FROM near)")

    def __init__(self, root: Path) -> None:
        self.path = root / "sqlite-edges" / "graph.db"
        self.db: sqlite3.Connection | None = None

    def drop(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        self.path.unlink(missing_ok=True)

    def build(self, data: GraphData) -> dict[str, float]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.execute("CREATE TABLE edges (src TEXT NOT NULL, dst TEXT NOT NULL, "
                   "PRIMARY KEY (src, dst)) WITHOUT ROWID")
        db.executemany("INSERT INTO edges VALUES (?, ?)", data.edges)
        db.execute("CREATE INDEX edges_dst ON edges (dst, src)")
        db.commit()
        self.db = db
        return {}

    def search(self, title: str, k: int, variant: str) -> list[str]:
        assert self.db is not None
        rows = self.db.execute(self.HOP1 if variant == "hop1" else self.HOP2, (title,))
        return [r[0] for r in rows if r[0] != title]

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path)

    def info(self) -> dict:
        return {"index": "primary key (src, dst) and an index on (dst, src)",
                "size_scope": "the SQLite database file"}


class Neo4jGraph(StoreSteps):
    """Neo4j Community over Bolt, one long-lived session, auto-commit reads.

    Every build starts on a new data volume (`fresh`): Community cannot drop its
    database, and deleting the nodes leaves the store files at their largest size, so
    repeated loads into one volume would report the biggest store ever held. The
    size is read after a clean restart (`settle`), whose shutdown writes a checkpoint,
    since Community has no `db.checkpoint()` procedure."""

    name = "neo4j"
    variants = ("hop1", "hop2")
    HOP1 = "MATCH (n:Note {title: $t})--(m:Note) RETURN DISTINCT m.title"
    HOP2 = "MATCH (n:Note {title: $t})-[*1..2]-(m:Note) WHERE m <> n RETURN DISTINCT m.title"
    CONSTRAINT = ("CREATE CONSTRAINT note_title IF NOT EXISTS "
                  "FOR (n:Note) REQUIRE n.title IS UNIQUE")
    SERVICE, VOLUME, CONTAINER = "neo4j", "lrr_neo4j", "lrr-neo4j-1"
    SHUTDOWN_S = 300  # time a clean shutdown gets before Docker kills the server
    READY_S = 180.0   # time a restarted server gets to answer again

    def __init__(self) -> None:
        self._connect()

    def _connect(self) -> None:
        uri, auth = NEO4J
        self.driver = GraphDatabase.driver(uri, auth=auth)
        self.session = self.driver.session(database="neo4j")
        self.session.run(self.CONSTRAINT).consume()

    def _answers(self) -> bool:
        uri, auth = NEO4J
        driver = GraphDatabase.driver(uri, auth=auth)
        try:
            with driver.session(database="neo4j") as session:
                session.run("RETURN 1").consume()
            return True
        except (DriverError, Neo4jError, OSError):
            return False
        finally:
            driver.close()

    def _restart(self, how: Callable[[], None]) -> float:
        self.session.close()
        self.driver.close()
        start = time.perf_counter()
        how()
        compose.wait_until(self._answers, self.READY_S)
        self._connect()
        return time.perf_counter() - start

    def fresh(self) -> None:
        self._restart(lambda: compose.recreate(self.SERVICE, self.VOLUME))

    def settle(self) -> dict[str, float]:
        seconds = self._restart(lambda: compose.restart_clean(self.SERVICE, self.SHUTDOWN_S))
        return {"restart_s": round(seconds, 1)}

    def drop(self) -> None:
        self.session.run("MATCH (n:Note) CALL (n) { DETACH DELETE n } "
                         "IN TRANSACTIONS OF 10000 ROWS").consume()

    def build(self, data: GraphData) -> dict[str, float]:
        start = time.perf_counter()
        for batch in _batches(data.titles, 5000):
            self.session.run("UNWIND $rows AS t CREATE (:Note {title: t})",
                             rows=batch).consume()
        loaded = time.perf_counter()
        for batch in _batches([list(e) for e in data.edges], 5000):
            self.session.run(
                "UNWIND $rows AS r MATCH (a:Note {title: r[0]}), (b:Note {title: r[1]}) "
                "CREATE (a)-[:LINKS_TO]->(b)", rows=batch).consume()
        return {"nodes_s": loaded - start, "edges_s": time.perf_counter() - loaded}

    def search(self, title: str, k: int, variant: str) -> list[str]:
        result = self.session.run(self.HOP1 if variant == "hop1" else self.HOP2, t=title)
        return [record[0] for record in result]

    def floor(self) -> None:
        self.session.run("RETURN 1").consume()

    def size_bytes(self) -> dict[str, int]:
        store = container_bytes(self.CONTAINER, "/data/databases/neo4j")
        logs = container_bytes(self.CONTAINER, "/data/transactions/neo4j")
        return {"allocated": store["allocated"], "apparent": store["apparent"],
                "transaction_logs_allocated": logs["allocated"],
                "transaction_logs_apparent": logs["apparent"]}

    def info(self) -> dict:
        count = self.session.run("MATCH (:Note)-[r:LINKS_TO]->() RETURN count(r)").single()
        return {"index": "unique constraint on Note.title",
                "relationships": count[0] if count else 0,
                "size_scope": ("store files of the neo4j database, without its transaction "
                               "logs or the system database")}


def _batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]

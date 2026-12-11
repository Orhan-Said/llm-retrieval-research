"""What limits a Postgres statement: EXPLAIN on the first questions of each variant.

`plan_check` (quality pass) reads the plan without running it and says whether the
store's index was used. `explain_pass` (timed pass, after the rounds) runs `EXPLAIN
(ANALYZE, BUFFERS, FORMAT JSON)` and records execution and planning time, buffers,
parallel workers, the index node, and the share of execution time spent in the BM25
part and in the vector part. EXPLAIN ANALYZE adds per-row overhead, so these shares are
compared with each other and node times are never compared with the client's p50.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from typing import Any

from psycopg import sql

from lrr.next.pg_bm25.settings import DEPTH, EXPLAIN_QUESTIONS, POOL, Query

LEX_ALIASES = ("lex", "a")  # the BM25 part of the one statement, inlined or not
VEC_ALIASES = ("vec", "b")  # the vector part
SCANS = ("Index Scan", "Index Only Scan", "Bitmap Heap Scan", "Seq Scan", "Custom Scan")
HEAD_NODES = 8


def walk(node: dict) -> Iterator[dict]:
    yield node
    for child in node.get("Plans", []):
        yield from walk(child)


def _node_ms(node: dict) -> float:
    return float(node.get("Actual Total Time", 0.0)) * float(node.get("Actual Loops", 1))


def index_nodes(root: dict) -> list[str]:
    """Every node that reads an index: its type and the index it names."""
    found = []
    for node in walk(root):
        if "Index Name" in node:
            found.append(f"{node['Node Type']} using {node['Index Name']}")
        elif node.get("Node Type") == "Custom Scan":
            found.append(f"Custom Scan ({node.get('Custom Plan Provider', '')})")
    return found


def uses_index(root: dict, index: str) -> bool:
    """The named index is read, or a ParadeDB scan (which reads its bm25 index) runs."""
    return any(index in node or "ParadeDB" in node for node in index_nodes(root))


def _part_ms(root: dict, aliases: Sequence[str]) -> float | None:
    for alias in aliases:
        for node in walk(root):
            if node.get("Alias") == alias and node.get("Node Type") == "Subquery Scan":
                return _node_ms(node)
    return None


def _scan_ms(root: dict, table: str) -> float | None:
    """The topmost scan of a keyword statement's table: where the BM25 work happens."""
    for node in walk(root):
        if node.get("Node Type") in SCANS and node.get("Relation Name") == table:
            return _node_ms(node)
    return None


def summarise_plan(explained: dict, table: str, hybrid: bool) -> dict:
    root = explained["Plan"]
    execution = float(explained["Execution Time"])
    bm25 = _part_ms(root, LEX_ALIASES) if hybrid else _scan_ms(root, table)
    vector = _part_ms(root, VEC_ALIASES) if hybrid else 0.0
    nodes = index_nodes(root)
    return {"execution_ms": execution, "planning_ms": float(explained["Planning Time"]),
            "shared_hit": int(root.get("Shared Hit Blocks", 0)),
            "read_outside_shared": int(root.get("Shared Read Blocks", 0)),
            "workers_launched": sum(int(n.get("Workers Launched", 0)) for n in walk(root)),
            "index_node": nodes[0] if nodes else None,
            "bm25_share": None if bm25 is None or not execution else bm25 / execution,
            "vector_share": None if vector is None or not execution else vector / execution,
            "plan_head": [f"{n['Node Type']} {n.get('Alias', '')}".strip()
                          for n in list(walk(root))[:HEAD_NODES]]}


def _explain(store: Any, query: Query, variant: str, analyze: bool) -> dict:
    statement, params = store.statement(query, DEPTH, variant)
    head = ("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " if analyze else "EXPLAIN (FORMAT JSON) ")
    rows = store.db.execute(sql.SQL(head) + statement, params, prepare=False).fetchall()
    found = rows[0][0]
    return (json.loads(found) if isinstance(found, str) else found)[0]


def table_of(store: Any) -> str:
    """The relation the store's keyword statement reads."""
    return store.table if isinstance(store.table, str) else "lexical"


def explain_pass(store: Any, variant: str, queries: Sequence[Query],
                 n: int = EXPLAIN_QUESTIONS) -> list[dict]:
    if hasattr(store, "apply"):
        store.apply(variant)
    hybrid = hasattr(store, "parts")
    return [{"store": store.name, "variant": variant, "id": query.id,
             **summarise_plan(_explain(store, query, variant, True), table_of(store), hybrid)}
            for query in queries[:n]]


def plan_check(store: Any, variant: str, queries: Sequence[Query], indexes: Sequence[str],
               n: int = EXPLAIN_QUESTIONS) -> dict:
    """Whether every one of the first n plans reads each of `indexes`."""
    if hasattr(store, "apply"):
        store.apply(variant)
    failed, seen = [], ""
    for query in queries[:n]:
        root = _explain(store, query, variant, False)["Plan"]
        if not all(uses_index(root, index) for index in indexes):
            failed.append(query.id)
            seen = seen or "; ".join(index_nodes(root)) or "no index read"
    detail = f"first {min(n, len(queries))} questions; indexes {', '.join(indexes)}"
    return {"check": "plan_uses_index", "store": store.name, "variant": variant,
            "passed": not failed, "failed_ids": failed,
            "detail": detail + (f"; first failure read: {seen}" if failed else "")}


def inprocess_pass(store: Any, variant: str, queries: Sequence[Query],
                   n: int = EXPLAIN_QUESTIONS) -> list[dict]:
    """The study's hybrid times its BM25 and dense parts apart, in an untimed pass."""
    rows = []
    for query in queries[:n]:
        start = time.perf_counter()
        store.index.bm25(query.text, POOL)
        lexical = time.perf_counter()
        store.index.dense(query.vector, POOL)
        dense = time.perf_counter()
        store.rank(query, DEPTH, variant)
        total = (time.perf_counter() - dense) * 1000
        rows.append({"store": store.name, "variant": variant, "id": query.id,
                     "execution_ms": total, "planning_ms": None,
                     "bm25_share": (lexical - start) * 1000 / total if total else None,
                     "vector_share": (dense - lexical) * 1000 / total if total else None,
                     "workers_launched": 0, "index_node": "in process"})
    return rows


def limiter(p50_ms: float, floor_ms: float | None, exec_ms: float | None,
            bm25_share: float | None, vector_share: float | None, workers: float | None) -> str:
    """The design's rule, in its order."""
    if floor_ms is not None and floor_ms >= p50_ms / 2:
        return "round trip"
    if bm25_share is not None and bm25_share >= 0.5:
        return "BM25 part"
    if vector_share is not None and vector_share >= 0.5:
        return f"vector scan ({workers or 0:g} workers)"
    if exec_ms is not None and exec_ms < p50_ms / 2:
        return "client and protocol"
    return "no single part"

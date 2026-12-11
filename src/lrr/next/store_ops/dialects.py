"""One filter written in the query language of each store, and the guards that keep
every object of this follow-up apart from the published benchmark's.

Postgres gets the filter values as SQL literals, not parameters, so the planner sees
the constants when it estimates how many rows pass, as `PgvectorStore.query` does for
LIMIT. LanceDB takes a SQL text; sqlite-vec takes placeholders; Qdrant takes models.
"""

from __future__ import annotations

import re

from psycopg import sql
from qdrant_client import models

from lrr.next.store_ops.settings import FIELDS, PREFIX, PUBLISHED_NAMES, Cond, Filter

SIGNS = {"lt": "<", "ge": ">=", "eq": "="}
NAME = re.compile(rf"{PREFIX}[a-z0-9_]+")


def _field(cond: Cond) -> str:
    if cond.field not in FIELDS:
        raise ValueError(f"unknown metadata field {cond.field!r}")
    return cond.field


def _values(cond: Cond) -> list[int | str]:
    if cond.op != "in" or not isinstance(cond.value, tuple):
        raise ValueError(f"{cond}: 'in' takes a tuple of values")
    return list(cond.value)


# Column names and operators as SQL text from constants, never from data.
SQL_FIELDS = {"division": sql.SQL("division"), "type": sql.SQL("type"),
              "severity": sql.SQL("severity"), "year": sql.SQL("year")}
SQL_SIGNS = {"lt": sql.SQL("<"), "ge": sql.SQL(">="), "eq": sql.SQL("=")}


def sql_where(f: Filter) -> sql.Composable:
    parts: list[sql.Composable] = []
    for cond in f.conds:
        field = SQL_FIELDS[_field(cond)]
        if cond.op == "in":
            listed = sql.SQL(", ").join(sql.Literal(v) for v in _values(cond))
            parts.append(sql.SQL("{} IN ({})").format(field, listed))
        else:
            parts.append(sql.SQL("{} {} {}").format(field, SQL_SIGNS[cond.op],
                                                    sql.Literal(cond.value)))
    return sql.SQL(" AND ").join(parts)


def _lance_literal(value: object) -> str:
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if not isinstance(value, int):
        raise TypeError(f"{value!r}: a filter value is a string or an integer")
    return str(value)


def lance_where(f: Filter) -> str:
    parts = []
    for cond in f.conds:
        if cond.op == "in":
            listed = ", ".join(_lance_literal(v) for v in _values(cond))
            parts.append(f"{_field(cond)} IN ({listed})")
        else:
            parts.append(f"{_field(cond)} {SIGNS[cond.op]} {_lance_literal(cond.value)}")
    return " AND ".join(parts)


def sqlite_where(f: Filter) -> tuple[str, list[int | str]]:
    parts: list[str] = []
    params: list[int | str] = []
    for cond in f.conds:
        if cond.op == "in":
            values = _values(cond)
            parts.append(f"{_field(cond)} IN ({', '.join('?' * len(values))})")
            params += values
        else:
            if isinstance(cond.value, tuple):
                raise ValueError(f"{cond}: only 'in' takes several values")
            parts.append(f"{_field(cond)} {SIGNS[cond.op]} ?")
            params.append(cond.value)
    return " AND ".join(parts), params


def _number(cond: Cond) -> int:
    if not isinstance(cond.value, int):
        raise TypeError(f"{cond}: a range takes a number")
    return cond.value


def _qdrant_condition(cond: Cond) -> models.FieldCondition:
    key = _field(cond)
    if cond.op == "lt":
        return models.FieldCondition(key=key, range=models.Range(lt=_number(cond)))
    if cond.op == "ge":
        return models.FieldCondition(key=key, range=models.Range(gte=_number(cond)))
    if cond.op == "eq":
        if isinstance(cond.value, tuple):
            raise ValueError(f"{cond}: '=' takes one value")
        return models.FieldCondition(key=key, match=models.MatchValue(value=cond.value))
    words = [v for v in _values(cond) if isinstance(v, str)]
    if len(words) != len(_values(cond)):
        raise ValueError(f"{cond}: 'in' is used on text fields only")
    return models.FieldCondition(key=key, match=models.MatchAny(any=words))


def qdrant_filter(f: Filter) -> models.Filter:
    return models.Filter(must=[_qdrant_condition(cond) for cond in f.conds])


def check_name(name: str) -> str:
    """A table, collection or folder name of this follow-up: `ops_` and lower-case
    letters, digits and '_', and never a name of the published benchmark."""
    if not NAME.fullmatch(name) or name in PUBLISHED_NAMES:
        raise ValueError(f"{name!r}: store_ops objects are named {PREFIX}<lower-case name>")
    return name


def published_at(store: object, name: str) -> object:
    """Point a published server store at a new `ops_` name before any call that could
    touch the server. QdrantStore names its collection in `collection`; PgvectorStore
    names its table and index in `table` and `index`; every destructive method reads
    those attributes, and the constructors create nothing but a client."""
    check_name(name)
    if hasattr(store, "collection"):
        store.collection = name  # type: ignore[attr-defined]
    elif hasattr(store, "table") and hasattr(store, "index"):
        store.table = sql.Identifier(name)  # type: ignore[attr-defined]
        store.index = sql.Identifier(f"{name}_hnsw")  # type: ignore[attr-defined]
    else:
        raise TypeError(f"{type(store).__name__} names no server object")
    return store

"""A fake Postgres connection for the pg_bm25 stores, and inputs built from the
four-note toy of tests/toy.py, so the stores can be driven without a server."""

import types

import numpy as np
from toy import NOTES, VECTORS, fake_embed

from lrr.corpus import Chunk
from lrr.next.pg_bm25.analysis import fts5_tokens, presplit
from lrr.next.pg_bm25.inputs import Inputs, make_query


class FakeCopy:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def set_types(self, types_):
        self.sink.append(("types", tuple(types_)))

    def write_row(self, row):
        self.sink.append(("row", tuple(row)))


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def copy(self, statement):
        text = statement if isinstance(statement, str) else statement.as_string(None)
        self.conn.sent.append((text, None, None))
        return FakeCopy(self.conn.copied)


class FakeConnection:
    """Keeps what it was sent; `answer(text)` gives the rows of a statement."""

    def __init__(self, answer=None):
        self.sent: list[tuple[str, object, object]] = []
        self.copied: list[tuple] = []
        self.answer = answer or (lambda _text: [])

    def execute(self, query, params=None, *, prepare=None):
        text = query if isinstance(query, str) else query.as_string(None)
        self.sent.append((text, params, prepare))
        rows = self.answer(text)
        return types.SimpleNamespace(fetchall=lambda: rows,
                                     fetchone=lambda: rows[0] if rows else None,
                                     statusmessage="OK")

    def cursor(self):
        return FakeCursor(self)

    def add_notice_handler(self, _handler):
        pass

    def remove_notice_handler(self, _handler):
        pass

    def texts(self) -> list[str]:
        return [text for text, _, _ in self.sent]


def toy_inputs() -> Inputs:
    chunks = [Chunk(f"{t}#0", t, 0, text, 20) for t, text in NOTES.items()]
    vectors = np.array([VECTORS[c.doc] for c in chunks], dtype=np.float32)
    texts = [c.text for c in chunks]
    tokens = fts5_tokens(texts)
    return Inputs("T", chunks, vectors, [presplit(t) for t in texts], tokens, tokens,
                  frozenset())


def toy_query(text: str, qid: str = "Q1"):
    return make_query(qid, text, fake_embed([text])[0], frozenset())

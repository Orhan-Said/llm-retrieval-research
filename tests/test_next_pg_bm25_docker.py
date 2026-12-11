"""The pg_bm25 stores against the two real servers, on a six-row toy. Off by default,
because they need the containers postgres-textsearch and paradedb:

    LRR_DOCKER_TESTS=1 uv run pytest tests/test_next_pg_bm25_docker.py

The BM25 scores below were worked out by hand with Lucene's IDF over these tokens
(N 6, average length 26 / 6); for row 1, kiwi 1.4470 + owner 0.7157 + project 0.7157.
"""

import os

import numpy as np
import pytest

from lrr.corpus import Chunk
from lrr.next.pg_bm25 import pg, pgbase, reference
from lrr.next.pg_bm25 import sql as q
from lrr.next.pg_bm25.analysis import fts5_tokens, presplit
from lrr.next.pg_bm25.inputs import Inputs, make_query
from lrr.next.pg_bm25.settings import ENGLISH_CONFIG, PARADEDB_PRIMARY, TEXTSEARCH_CONFIG
from lrr.next.pg_bm25.stores_hybrid import PgHybrid
from lrr.next.pg_bm25.stores_lexical import ParadedbStore, TextsearchStore
from lrr.retrieval import methods

pytestmark = pytest.mark.skipif(os.environ.get("LRR_DOCKER_TESTS") != "1",
                                reason="set LRR_DOCKER_TESTS=1 with the containers running")

TEXTS = ["INC-1083 the payment gateway owner was paged", "kiwi owner project kiwi",
         "project kiwi notes", "unrelated mango text", "owner of the project is Dana",
         "nothing here"]
VECTORS = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0.6, 0.8, 0, 0], [0.8, 0.6, 0, 0],
                    [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
KIWI = [2.8783692, 1.9708451, 1.1978253, 0.5149093]


def toy() -> Inputs:
    chunks = [Chunk(f"d{i}#0", f"d{i}", 0, text, 8) for i, text in enumerate(TEXTS)]
    tokens = fts5_tokens(TEXTS)
    return Inputs("T", chunks, VECTORS, [presplit(t) for t in TEXTS], tokens, tokens,
                  frozenset())


def ask(text: str):
    return make_query("Q", text, np.array([1, 0, 0, 0], dtype=np.float32), frozenset())


@pytest.fixture(autouse=True)
def clean():
    # The tests drop every pgbm25 object, so they hold the lock a command holds and are
    # refused while a quality or timed pass runs.
    with pg.exclusive():
        yield
        for server in ("textsearch", "paradedb"):
            conn = pg.connect(server)
            pg.drop_everything(conn)
            conn.close()


def built(store):
    store.drop()
    store.build(toy())
    store.settle()
    return store


def test_both_extensions_score_bm25_with_lucene_idf():
    textsearch = built(TextsearchStore("pg_textsearch", TEXTSEARCH_CONFIG, "text", 1.2, 0.75,
                                       ("question",)))
    found = textsearch.rank(ask("kiwi owner project"), 30, "question")
    assert found.ids == [1, 2, 4, 0]
    assert [-s for _, s in found.hits] == pytest.approx(KIWI, abs=1e-5)
    paradedb = built(ParadedbStore("paradedb", PARADEDB_PRIMARY, "text", ("question",)))
    found = paradedb.rank(ask("kiwi owner project"), 30, "question")
    assert found.ids == [1, 2, 4, 0]
    assert [s for _, s in found.hits] == pytest.approx(KIWI, abs=1e-5)
    matrix, vocab, lengths = reference.term_matrix(toy().tokens)
    scores = reference.bm25_scores(matrix, lengths, reference.query_ids(
        ["kiwi", "owner", "project"], vocab), "lucene")
    assert [s for _, s in reference.top(scores, 30)] == pytest.approx(KIWI, abs=1e-5)
    once = paradedb.rank(ask("kiwi"), 30, "question").hits
    twice = paradedb.rank(ask("kiwi kiwi"), 30, "question").hits
    assert [s for _, s in twice] == pytest.approx([2 * s for _, s in once], rel=1e-5)
    assert "Custom Scan (ParadeDB Base Scan)" in " ".join(
        r[0] for r in paradedb.execute(*_explain(paradedb)))
    textsearch.db.execute("SET enable_seqscan = off")
    assert "Index Scan using pgbm25_pg_textsearch_bm25" in " ".join(
        r[0] for r in textsearch.execute(*_explain(textsearch)))


def _explain(store):
    statement, params = store.statement(ask("kiwi"), 30, "question")
    return q.sql.SQL("EXPLAIN ") + statement, params


def test_the_english_configuration_reads_a_hyphenated_number_as_signed():
    store = built(TextsearchStore("pg_textsearch-english", ENGLISH_CONFIG, "text", 1.2, 0.75,
                                  ("question",)))
    assert store.rank(ask("1083"), 30, "question").ids == []
    assert store.rank(ask("INC-1083"), 30, "question").ids == [0]
    assert store.info()["signed_number_chunks"] == 1


def test_the_one_statement_hybrid_is_the_studys_fusion():
    store = built(PgHybrid("pg_textsearch-hybrid", "textsearch", hnsw=False))
    query = ask("kiwi owner project")
    lexical, vector, dropped = store.parts(query, "question")
    # six rows are read sequentially, which scores the two rows without a query word 0
    assert (lexical, dropped) == ([1, 2, 4, 0], 2)
    assert vector[:6] == [0, 3, 2, 1, 4, 5]
    assert store.search(query, 30, "question") == [0, 1, 2, 4, 3, 5]
    assert [i for i, _ in methods.rrf([lexical, vector])] == [0, 1, 2, 4, 3, 5]
    paradedb = built(PgHybrid("paradedb-hybrid", "paradedb", hnsw=False))
    assert paradedb.search(query, 30, "question") == [0, 1, 2, 4, 3, 5]


def test_every_pgbm25_object_is_dropped():
    built(TextsearchStore("pg_textsearch", TEXTSEARCH_CONFIG, "text", 1.2, 0.75,
                          ("question",)))
    conn = pg.connect("textsearch")
    assert pg.drop_everything(conn) == ["pgbm25_pg_textsearch"]
    assert conn.execute(q.LIST_TABLES).fetchall() == []
    assert not pgbase.nostop_exists(conn)
    conn.close()


def test_a_second_command_cannot_take_the_servers_while_one_holds_them():
    with pytest.raises(SystemExit, match="another pg_bm25 command"), pg.exclusive():
        raise AssertionError("a second holder took the lock")

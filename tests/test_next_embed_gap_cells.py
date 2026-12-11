"""One index per cell of the embed_gap follow-up, built beside the base index and
never by changing it."""

import numpy as np

from lrr.next.embed_gap import cells
from lrr.next.embed_gap.settings import CELL
from lrr.retrieval import methods

KIWI = "Which note mentions kiwi?"


def test_the_toy_index_ranks_as_expected(bench):
    assert methods.dense(bench.index, KIWI).docs == ["Beta", "Alpha", "Gamma", "Delta"]


def test_a_cell_gets_new_vectors_and_the_base_keeps_its_own(bench):
    base = bench.index
    mine = cells.cell_index(base, CELL["QI-PH"], np.eye(4, dtype=np.float32), base.docs)
    assert methods.dense(mine, KIWI).docs == ["Alpha", "Beta", "Gamma", "Delta"]
    assert methods.dense(base, KIWI).docs == ["Beta", "Alpha", "Gamma", "Delta"]
    np.testing.assert_array_equal(base.vectors[0], np.array([0.6, 0, 0, 0.8], dtype=np.float32))
    assert mine.embedder == "bge-base"
    assert mine.cache is not base.cache


def test_a_q0_cell_embeds_its_questions_without_the_instruction(bench):
    base = bench.index
    mine = cells.cell_index(base, CELL["Q0-P0"], base.vectors, base.docs)
    assert (mine.embedder, base.embedder) == ("bge-base-noinst", "fake")
    assert cells.cell_index(base, CELL["E-QP"], base.vectors, base.docs).embedder == "e5-base"


def test_the_all_arm_puts_the_header_in_the_keyword_index_too(bench):
    base = bench.index
    mine = cells.cell_index(base, CELL["QI-PH-all"], base.vectors, base.docs)
    query = "SELECT text FROM chunks WHERE rowid = 1"
    assert mine.fts.execute(query).fetchone()[0].startswith("Alpha\n\n---\ntype: project")
    assert base.fts.execute(query).fetchone()[0].startswith("---\ntype: project")
    assert mine.fts is not base.fts
    assert mine.chunks[0].text.startswith("Alpha\n\n")
    assert base.chunks[0].text.startswith("---")
    vec = cells.cell_index(base, CELL["QI-PH"], base.vectors, base.docs)
    assert vec.fts is base.fts and vec.chunks is base.chunks


def test_shifted_dense_searches_with_the_vector_it_is_given(bench):
    result = cells.shifted_dense(bench.index, np.array([0, 0, 1, 0], dtype=np.float32))
    assert result.docs == ["Gamma", "Alpha", "Beta", "Delta"]
    assert result.contexts[0].startswith("[Gamma]\n")


def test_retrievers_are_the_published_functions():
    found = cells.retrievers(CELL["QI-P0"])
    assert list(found) == ["dense", "hybrid_rerank", "graph_expand"]
    assert found["dense"] is methods.dense
    assert found["hybrid_rerank"] is methods.hybrid_rerank
    assert found["graph_expand"].__name__ == "graph_expand"

"""The NumPy BM25 over FTS5's tokens, with FTS5's and Lucene's IDF."""

import numpy as np
import pytest

from lrr.next.pg_bm25 import reference
from lrr.next.pg_bm25.analysis import fts5_tokens

TEXTS = ["kiwi once and other words here", "kiwi kiwi banana", "mango only"]


def test_bm25_scores_with_both_idf_formulas():
    tokens = fts5_tokens(TEXTS)
    matrix, vocab, lengths = reference.term_matrix(tokens)
    query = [vocab["kiwi"]]
    fts5 = reference.bm25_scores(matrix, lengths, query, "fts5")
    lucene = reference.bm25_scores(matrix, lengths, query, "lucene")
    assert fts5[0] == pytest.approx(7.934426229508198e-07)
    assert fts5[1] == pytest.approx(1.4491017964071859e-06)
    assert fts5[2] == 0.0
    assert lucene[0] == pytest.approx(0.37292091238514113)
    assert lucene[1] == pytest.approx(0.6810831034578925)
    assert reference.top(fts5, 30) == [(1, pytest.approx(1.4491017964071859e-06)),
                                       (0, pytest.approx(7.934426229508198e-07))]
    assert [i for i, _ in reference.top(lucene, 30)] == [1, 0]


def test_a_repeated_query_token_counts_twice_and_an_unknown_one_not_at_all():
    tokens = fts5_tokens(TEXTS)
    matrix, vocab, lengths = reference.term_matrix(tokens)
    once = reference.bm25_scores(matrix, lengths, [vocab["kiwi"]], "lucene")
    twice = reference.bm25_scores(matrix, lengths, [vocab["kiwi"], vocab["kiwi"]], "lucene")
    assert np.allclose(twice, 2 * once)
    assert reference.query_ids(["kiwi", "papaya"], vocab) == [vocab["kiwi"]]

"""The link bonus: z-scores over a question's pool, the top notes, the notes they link,
and the order after the bonus (lrr.next.link_rank.bonus)."""

from lrr.next.link_rank import bonus


def test_zscores_use_the_population_spread_of_the_pool():
    assert [round(z, 4) for z in bonus.zscores([3.0, 2.0, 1.0, 0.0])] == [
        1.3416, 0.4472, -0.4472, -1.3416]
    assert bonus.zscores([2.0, 2.0]) == [0.0, 0.0]
    assert bonus.zscores([5.0]) == [0.0]
    assert bonus.zscores([]) == []


def test_a_linked_note_moves_past_a_note_within_the_bonus():
    links = {"A": ["C"]}
    assert bonus.order(["A", "B", "C", "D"], [3.0, 2.0, 1.0, 0.0], links, 1, 1.0) == [
        0, 2, 1, 3]
    assert bonus.order(["A", "B", "C", "D"], [3.0, 2.0, 1.0, 0.0], links, 1, 0.5) == [
        0, 1, 2, 3]
    assert bonus.order(["A", "B", "C", "D"], [3.0, 2.0, 1.0, 0.0], links, 1, 0.0) == [
        0, 1, 2, 3]


def test_no_spread_means_no_bonus():
    assert bonus.order(["A", "C"], [1.0, 1.0], {"A": ["C"]}, 1, 5.0) == [0, 1]


def test_boosted_notes_are_linked_from_a_top_note_in_the_pool_and_not_top_notes():
    assert bonus.boosted(["A"], {"A": ["A", "B"]}, ["A", "B"]) == ["B"]
    assert bonus.boosted(["A"], {"A": ["Z"]}, ["A", "B"]) == []
    assert bonus.boosted(["A", "B"], {"A": ["C", "B"], "B": ["C", "D"]},
                         ["A", "B", "C", "D"]) == ["C", "D"]


def test_top_notes_are_ordered_by_their_best_chunk():
    assert bonus.top_notes(["A", "A", "B", "C", "D"], [5.0, 4.0, 3.0, 2.0, 1.0], 3) == [
        "A", "B", "C"]
    assert bonus.top_notes(["A", "B", "A"], [1.0, 2.0, 3.0], 2) == ["A", "B"]


def test_inputs_are_not_mutated():
    docs, logits, links = ["A", "B", "C"], [1.0, 3.0, 2.0], {"B": ["A"]}
    copies = (list(docs), list(logits), {"B": ["A"]})
    assert bonus.order(docs, logits, links, 1, 2.0) == [1, 0, 2]
    assert (docs, logits, links) == copies
    assert bonus.order(tuple(docs), tuple(logits), links, 1, 2.0) == [1, 0, 2]


def test_the_offline_order_reads_a_trace():
    trace = {"chunk_docs": ["A", "B", "C", "C"], "logits": [3.0, 2.0, 1.0, 0.0],
             "top_links": {"A": ["C"], "B": [], "C": []}}
    assert bonus.offline_docs(trace, 1, 1.0) == ["A", "C", "B"]
    assert bonus.offline_docs(trace, 1, 0.0) == ["A", "B", "C"]

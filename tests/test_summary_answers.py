"""The answer tables of lrr.summary_answers, on hand-made rows whose every expected
cell can be worked out by hand."""

import csv
import math

import pytest

from lrr import summary, summary_answers, summary_generation
from lrr.store import append_row


def row(i, em, kind="factoid", answer_kind="entity", abstained=0.0, **more):
    return {"id": i, "type": kind, "subtype": "x", "answer_kind": answer_kind, "em": em,
            "f1": em, "abstained": abstained, "parsed": True, "usd": 0.01, "calls": [],
            "context_ids": ["c1"], "context_tokens": 50, "total_s": 1.0, "llm_s": 0.5,
            "trace": {}, "truncated": False, "ranked": True, **more}


def failure(i, kind="factoid", **more):
    return {"id": i, "type": kind, "subtype": "x", "answer_kind": "entity",
            "error": "TimeoutError: x", "calls": [], "usd": 0.002, **more}


@pytest.fixture
def raw(tmp_path, monkeypatch):
    for module in (summary, summary_generation, summary_answers):
        monkeypatch.setattr(module, "RAW", tmp_path / "raw", raising=False)
        monkeypatch.setattr(module, "OUT", tmp_path / "summary", raising=False)
    return tmp_path / "raw" / "generation"


def write(generation, corpus, arm, repeats):
    """`repeats` is one list of rows per repeat, written in order."""
    for repeat, rows in enumerate(repeats):
        for r in rows:
            append_row(generation / f"{corpus}__{arm}__r{repeat}.jsonl", r)


def ems(values, unanswerable=1.0):
    """Q1 and Q2 factoid, Q3 and Q4 multi-hop, U1 unanswerable."""
    kinds = ["factoid", "factoid", "multi-hop", "multi-hop"]
    rows = [row(f"Q{n}", em, kind) for n, (em, kind) in enumerate(zip(values, kinds), 1)]
    return [*rows, row("U1", unanswerable, "unanswerable", "none", 1.0)]


@pytest.fixture
def three_arms(raw):
    # per question over two repeats: dense 0.5, 0, 0, 0; hybrid 1, 1, 0.5, 1;
    # bm25 the same as dense, so it ties with dense everywhere
    write(raw, "toy", "dense", [ems([0.0, 0.0, 0.0, 0.0]), ems([1.0, 0.0, 0.0, 0.0])])
    write(raw, "toy", "bm25", [ems([0.0, 0.0, 0.0, 0.0]), ems([1.0, 0.0, 0.0, 0.0])])
    write(raw, "toy", "hybrid", [ems([1.0, 1.0, 1.0, 1.0], 0.0),
                                 ems([1.0, 1.0, 0.0, 1.0], 0.0)])
    return raw


def pairs_by(rows):
    return {(r["arm"], r["against"], r["questions"], r["metric"]): r for r in rows}


def pairs_in(corpus, rows):
    return pairs_by([r for r in rows if r["corpus"] == corpus])


def test_every_pair_is_stored_both_ways_without_the_unanswerable_group(three_arms):
    rows = summary_answers.answer_pairs(summary_generation.load_generation())
    # 3 arms: 6 ordered pairs, 3 groups (answerable, factoid, multi-hop), 2 metrics
    assert len(rows) == 36
    assert {r["questions"] for r in rows} == {"answerable", "factoid", "multi-hop"}
    assert list(rows[0]) == ["corpus", "arm", "against", "questions", "n", "metric", "diff",
                             "low", "high", "p", "p_holm", "family", "ahead", "behind"]


def test_a_pair_read_the_other_way_flips_its_sign_and_swaps_its_bounds(three_arms):
    pairs = pairs_by(summary_answers.answer_pairs(summary_generation.load_generation()))
    forward = pairs["hybrid", "dense", "answerable", "em"]
    back = pairs["dense", "hybrid", "answerable", "em"]
    # differences 0.5, 1, 0.5, 1: every one positive, so the bootstrap never reaches 0
    assert (forward["n"], forward["diff"], forward["low"], forward["high"]) == (4, 0.75, 0.5, 1.0)
    assert (back["n"], back["diff"], back["low"], back["high"]) == (4, -0.75, -1.0, -0.5)
    assert (forward["ahead"], forward["behind"]) == (4, 0)
    assert (back["ahead"], back["behind"]) == (0, 4)
    assert forward["p"] == back["p"] == 0.0002
    factoid = pairs["hybrid", "dense", "factoid", "f1"]
    assert (factoid["n"], factoid["diff"], factoid["ahead"]) == (2, 0.75, 2)


def test_holm_adjusts_over_the_unordered_pairs_of_a_group_and_metric(three_arms):
    pairs = pairs_by(summary_answers.answer_pairs(summary_generation.load_generation()))
    tie = pairs["bm25", "dense", "answerable", "em"]
    assert (tie["diff"], tie["low"], tie["high"], tie["p"]) == (0.0, 0.0, 0.0, 1.0)
    assert (tie["ahead"], tie["behind"]) == (0, 0)
    # family of 3: p = 0.0002, 0.0002, 1.0 -> 3 x 0.0002, then max(that, 2 x 0.0002), then 1
    expected = {("hybrid", "dense"): 0.0006, ("hybrid", "bm25"): 0.0006, ("bm25", "dense"): 1.0}
    for (a, b), adjusted in expected.items():
        for arm, against in ((a, b), (b, a)):
            line = pairs[arm, against, "answerable", "em"]
            assert (line["p_holm"], line["family"]) == (adjusted, 3)


@pytest.fixture
def families(raw):
    """Two corpora, so a family must not reach across corpora or question groups.

    toy, one repeat: dense and bm25 score 0, 0 on factoid Q1, Q2 and 1, 0, 0 on
    multi-hop Q3, Q4, Q5; hybrid scores 1, 1 and 0, 1, 1, so it is ahead on every
    question but Q3. other: hybrid is right on factoid Q1 where dense is wrong, and
    never answers multi-hop Q2, which dense gets right."""
    kinds = ["factoid", "factoid", "multi-hop", "multi-hop", "multi-hop"]
    for arm, values in (("dense", [0.0, 0.0, 1.0, 0.0, 0.0]), ("bm25", [0.0, 0.0, 1.0, 0.0, 0.0]),
                        ("hybrid", [1.0, 1.0, 0.0, 1.0, 1.0])):
        write(raw, "toy", arm, [[row(f"Q{n}", em, kind)
                                 for n, (em, kind) in enumerate(zip(values, kinds), 1)]])
    write(raw, "other", "dense", [[row("Q1", 0.0), row("Q2", 1.0, "multi-hop")]])
    write(raw, "other", "hybrid", [[row("Q1", 1.0), failure("Q2", "multi-hop")]])
    return raw


def test_a_family_is_one_corpus_one_question_group_and_one_metric(families):
    rows = summary_answers.answer_pairs(summary_generation.load_generation())
    toy, other = pairs_in("toy", rows), pairs_in("other", rows)
    # factoid: hybrid is ahead on both questions against dense and bm25, p at its floor
    # 0.0002 each, bm25 ties dense at p 1: Holm gives 3 x 0.0002 twice, then 1
    assert [(toy[a, b, "factoid", "em"]["p_holm"], toy[a, b, "factoid", "em"]["family"])
            for a, b in (("hybrid", "dense"), ("bm25", "hybrid"), ("bm25", "dense"))] == [
        (0.0006, 3), (0.0006, 3), (1.0, 3)]
    # answerable: differences 1, 1, -1, 1, 1 against dense and against bm25 alike, so
    # both pairs have one seeded bootstrap p, 0.1226; Holm multiplies the smaller two by
    # 3 (0.3678) and leaves the tie at 1
    ahead = toy["hybrid", "dense", "answerable", "em"]
    assert (ahead["n"], ahead["diff"], ahead["ahead"], ahead["behind"]) == (5, 0.6, 4, 1)
    assert ahead["p"] == toy["hybrid", "bm25", "answerable", "em"]["p"] == 0.1226
    for arm, against in (("hybrid", "dense"), ("dense", "hybrid"), ("hybrid", "bm25"),
                         ("bm25", "hybrid")):
        line = toy[arm, against, "answerable", "em"]
        assert (line["p"], line["p_holm"], line["family"]) == (0.1226, 0.3678, 3)
    assert toy["bm25", "dense", "answerable", "em"]["p_holm"] == 1.0
    # other has one pair: a family of 1, so Holm leaves p as it is
    alone = other["hybrid", "dense", "factoid", "em"]
    assert (alone["n"], alone["diff"], alone["p"], alone["p_holm"], alone["family"]) == (
        1, 1.0, 0.0002, 0.0002, 1)


def test_a_question_an_arm_never_answered_is_paired_as_a_zero(families):
    pairs = pairs_in("other", summary_answers.answer_pairs(summary_generation.load_generation()))
    # Q2: every hybrid row is an error, so hybrid scores 0 there against dense's 1
    lost = pairs["hybrid", "dense", "multi-hop", "em"]
    assert (lost["n"], lost["diff"], lost["low"], lost["high"]) == (1, -1.0, -1.0, -1.0)
    assert (lost["ahead"], lost["behind"]) == (0, 1)
    both = pairs["hybrid", "dense", "answerable", "em"]
    assert (both["n"], both["diff"], both["ahead"], both["behind"]) == (2, 0.0, 1, 1)
    assert pairs["dense", "hybrid", "answerable", "em"]["behind"] == 1


def test_a_difference_that_rounds_to_zero_is_written_without_a_sign(raw):
    # F1 differences 0.1, 0.2 and -0.3 add up to a float a hair off 0 in one direction
    # and a hair off the other way in the other; both orientations must read 0.0
    write(raw, "tiny", "dense", [[row("Q1", 0.0, f1=0.0), row("Q2", 0.0, f1=0.0),
                                  row("Q3", 0.0, f1=0.3)]])
    write(raw, "tiny", "hybrid", [[row("Q1", 0.0, f1=0.1), row("Q2", 0.0, f1=0.2),
                                   row("Q3", 0.0, f1=0.0)]])
    pairs = pairs_by(summary_answers.answer_pairs(summary_generation.load_generation()))
    for arm, against in (("hybrid", "dense"), ("dense", "hybrid")):
        line = pairs[arm, against, "answerable", "f1"]
        assert (line["diff"], math.copysign(1.0, line["diff"])) == (0.0, 1.0)
        assert "-0.0" not in [str(line[k]) for k in ("diff", "low", "high")]


def test_the_rows_against_dense_equal_the_dense_table(three_arms):
    loaded = summary_generation.load_generation()
    dense = {(r["arm"], r["questions"], r["metric"]): r
             for r in summary_generation.generation_pairs(loaded)
             if r["questions"] != "unanswerable"}
    mine = {(r["arm"], r["questions"], r["metric"]): r
            for r in summary_answers.answer_pairs(loaded) if r["against"] == "dense"}
    assert sorted(mine) == sorted(dense)
    assert len(mine) == 12
    for key, line in mine.items():
        assert [line[k] for k in ("n", "diff", "low", "high", "p")] == [
            dense[key][k] for k in ("n", "diff", "low", "high", "p")]


@pytest.fixture
def shown(raw):
    """dense, two repeats over Q1 to Q4: what it showed (recall@5) and how it did."""
    r0 = [row("Q1", 1.0, **{"recall@5": 1.0}),                      # shown, correct
          row("Q2", 0.0, **{"recall@5": 1.0}),                      # shown, wrong
          row("Q3", 0.0, "multi-hop", abstained=1.0, **{"recall@5": 0.5}),  # missing, NOT_FOUND
          row("Q4", 0.0, "multi-hop", **{"recall@5": 0.5}),         # missing, wrong
          row("U1", 1.0, "unanswerable", "none", 1.0)]
    r1 = [row("Q1", 0.0, abstained=1.0, **{"recall@5": 1.0}),       # shown, NOT_FOUND
          row("Q2", 1.0, **{"recall@5": 0.5}),                      # missing, correct
          row("Q3", 0.0, "multi-hop", **{"recall@5": 0.5}),         # missing, wrong
          failure("Q4", "multi-hop"),                               # retried below
          row("Q4", 1.0, "multi-hop", **{"recall@5": 1.0})]         # shown, correct
    write(raw, "toy", "dense", [r0, r1])
    # hybrid showed every evidence group every time: nothing to condition on when missing
    write(raw, "toy", "hybrid", [[row(f"Q{n}", 1.0, **{"recall@5": 1.0}) for n in (1, 2)]])
    # an agent records every note a tool listed, not a top-5 list
    write(raw, "toy", "agentic_vault", [[row("Q1", 1.0, ranked=False, evidence_shown=1.0)]])
    # kg_rag and text2sql carry recall@5, but over lists that are not what they showed
    write(raw, "toy", "kg_rag", [[row("Q1", 1.0, **{"recall@5": 1.0})]])
    write(raw, "toy", "text2sql", [[row("Q1", 1.0, **{"recall@5": 1.0})]])
    return raw


def test_the_evidence_split_counts_each_question_repeat_once(shown):
    table = {(r["arm"], r["questions"]): r
             for r in summary_answers.evidence_table(summary_generation.load_generation())}
    assert sorted(table) == [("dense", "answerable"), ("dense", "factoid"),
                             ("dense", "multi-hop"), ("hybrid", "answerable"),
                             ("hybrid", "factoid")]
    dense = table["dense", "answerable"]
    assert list(dense) == ["corpus", "arm", "questions", "attempts", "shown", "shown_correct",
                           "shown_not_found", "shown_wrong", "missing", "missing_correct",
                           "missing_not_found", "missing_wrong", "correct_given_shown",
                           "correct_given_missing", "not_found", "confident_wrong"]
    assert [dense[k] for k in list(dense)[3:]] == [8, 4, 2, 1, 1, 4, 1, 1, 2,
                                                   0.5, 0.25, 0.25, 0.375]
    factoid = table["dense", "factoid"]
    assert [factoid[k] for k in list(factoid)[3:]] == [4, 3, 1, 1, 1, 1, 1, 0, 0,
                                                       0.3333, 1.0, 0.25, 0.25]
    hops = table["dense", "multi-hop"]
    assert [hops[k] for k in list(hops)[3:]] == [4, 1, 1, 0, 0, 3, 0, 1, 2,
                                                 1.0, 0.0, 0.25, 0.5]


def test_a_share_with_no_attempt_behind_it_is_left_empty(shown):
    table = {(r["arm"], r["questions"]): r
             for r in summary_answers.evidence_table(summary_generation.load_generation())}
    hybrid = table["hybrid", "answerable"]
    assert (hybrid["attempts"], hybrid["missing"]) == (2, 0)
    assert (hybrid["correct_given_shown"], hybrid["correct_given_missing"]) == (1.0, None)


def test_an_abstained_answer_that_matches_still_counts_as_correct(raw):
    # NOT_FOUND is abstaining without an exact match: an exact match wins
    write(raw, "toy", "dense", [[row("Q1", 1.0, abstained=1.0, **{"recall@5": 1.0}),
                                 row("Q2", 0.0, abstained=1.0, **{"recall@5": 1.0})]])
    line = summary_answers.evidence_table(summary_generation.load_generation())[0]
    assert (line["questions"], line["attempts"]) == ("answerable", 2)
    assert (line["shown_correct"], line["shown_not_found"], line["shown_wrong"]) == (1, 1, 0)
    assert (line["correct_given_shown"], line["not_found"], line["confident_wrong"]) == (
        0.5, 0.5, 0.0)


@pytest.fixture
def hops(raw):
    def mq(i, em, hop, **more):
        return row(i, em, "multi-hop", subtype=hop, corpus="musique", **more)

    def lost(i, hop):
        return failure(i, "multi-hop", subtype=hop)

    # per question: M1 1, M2 0.5, M3 0.5, M4 0, M5 never answered so 0;
    # F1 below exact match on M1
    write(raw, "musique", "dense", [
        [mq("M1", 1.0, "2hop", f1=0.5), mq("M2", 0.0, "2hop"), mq("M3", 1.0, "3hop"),
         mq("M4", 0.0, "4hop"), lost("M5", "4hop")],
        [mq("M1", 1.0, "2hop", f1=0.5), mq("M2", 1.0, "2hop"), mq("M3", 0.0, "3hop"),
         mq("M4", 0.0, "4hop"), lost("M5", "4hop")]])
    write(raw, "toy", "dense", [ems([1.0, 1.0, 1.0, 1.0])])
    return raw


def test_musique_is_scored_by_hop_count(hops):
    rows = summary_answers.hop_table(summary_generation.load_generation())
    assert [list(r.values()) for r in rows] == [
        # 2hop: M1 1, M2 0.5 -> 0.75, Wilson on 1.5 of 2; F1 0.5 and 0.5
        ["musique", "dense", "2hop", 2, 0.75, 0.1979, 0.9733, 0.5],
        ["musique", "dense", "3hop", 1, 0.5, 0.0546, 0.9454, 0.5],
        # 4hop: M4 0 and the never-answered M5 0 -> 0 of 2
        ["musique", "dense", "4hop", 2, 0.0, 0.0, 0.6576, 0.0]]
    assert list(rows[0]) == ["corpus", "arm", "questions", "n", "em", "em_low", "em_high", "f1"]


def test_with_no_rows_it_says_so_and_writes_nothing(raw, capsys):
    summary_answers.main()
    assert capsys.readouterr().out.strip() == "no generation rows yet"
    assert not (raw.parent.parent / "summary").exists()


def test_main_writes_the_three_tables(three_arms, capsys):
    append_row(three_arms / "toy__dense__r0.jsonl", row("Q1", 1.0, **{"recall@5": 1.0}))
    write(three_arms, "musique", "dense", [[row("M1", 1.0, "multi-hop", subtype="2hop")]])
    summary_answers.main()
    out = three_arms.parent.parent / "summary"
    with (out / "generation_hops.csv").open(encoding="utf-8") as f:
        assert [line["questions"] for line in csv.DictReader(f)] == ["2hop"]
    with (out / "generation_evidence.csv").open(encoding="utf-8") as f:
        evidence = list(csv.DictReader(f))
    # dense now carries recall@5, on Q1 of repeat 0 only: its other rows count as missing
    assert [(e["arm"], e["questions"], e["attempts"], e["shown"]) for e in evidence] == [
        ("dense", "answerable", "8", "1"), ("dense", "factoid", "4", "1"),
        ("dense", "multi-hop", "4", "0")]
    with (out / "generation_pairs.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 36
    assert capsys.readouterr().out.count("generation_") == 3

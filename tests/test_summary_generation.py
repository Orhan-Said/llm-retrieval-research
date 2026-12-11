import pytest

from lrr import summary, summary_costs, summary_generation, summary_judge
from lrr.arms import kg
from lrr.store import append_row

TOY_QUESTIONS = [{"id": i, "type": kind, "subtype": "x", "answer_kind": answer_kind}
                 for i, kind, answer_kind in [("Q1", "factoid", "entity"),
                                              ("Q2", "multi-hop", "entity"),
                                              ("Q3", "multi-hop", "entity"),
                                              ("U1", "unanswerable", "none")]]


def call(usd=0.01):
    return {"purpose": "answer", "model": "fake", "fresh_input": 100, "cache_read": 900,
            "cache_write": 0, "output": 20, "seconds": 0.5, "usd": usd}


def row(i, em, kind="factoid", answer_kind="entity", abstained=0.0, seconds=1.0, **more):
    return {"id": i, "type": kind, "answer_kind": answer_kind, "em": em, "f1": em,
            "abstained": abstained, "parsed": True, "usd": 0.01, "calls": [call()],
            "context_ids": ["c1"], "context_tokens": 50, "total_s": seconds, "llm_s": 0.5, "trace": {},
            "truncated": False, **more}


def failure(i, usd, kind="factoid", answer_kind="entity"):
    """An error row as lrr.run_generation writes it: the calls paid before the failure."""
    return {"id": i, "type": kind, "subtype": "x", "answer_kind": answer_kind,
            "error": "TimeoutError: x", "calls": [call(usd)], "usd": usd}


@pytest.fixture
def raw(tmp_path, monkeypatch):
    for module in (summary, summary_generation, summary_judge):
        monkeypatch.setattr(module, "RAW", tmp_path / "raw", raising=False)
        monkeypatch.setattr(module, "OUT", tmp_path / "summary", raising=False)
    monkeypatch.setattr(kg, "OUT", tmp_path / "raw" / "kg")
    # "toy" has no question file: the summary measures completeness against this one
    monkeypatch.setattr(summary_generation, "load_questions", lambda _corpus: TOY_QUESTIONS)
    generation = tmp_path / "raw" / "generation"
    # dense: two repeats; Q2 fails first in repeat 0 and is then answered; Q3 never answered
    append_row(generation / "toy__dense__r0.jsonl", row("Q1", 1.0) | {"recall@5": 1.0})
    append_row(generation / "toy__dense__r0.jsonl", failure("Q2", 0.004, "multi-hop"))
    append_row(generation / "toy__dense__r0.jsonl", row("Q2", 0.0, "multi-hop"))
    append_row(generation / "toy__dense__r0.jsonl", failure("Q3", 0.005, "multi-hop"))
    append_row(generation / "toy__dense__r0.jsonl", row("U1", 1.0, "unanswerable", "none", 1.0))
    append_row(generation / "toy__dense__r1.jsonl", row("Q1", 0.0, seconds=3.0))
    append_row(generation / "toy__dense__r1.jsonl", row("Q2", 0.0, "multi-hop"))
    append_row(generation / "toy__dense__r1.jsonl", row("U1", 0.0, "unanswerable", "none", 0.0))
    for repeat in (0, 1):
        append_row(generation / f"toy__hybrid__r{repeat}.jsonl", row("Q1", 1.0))
        append_row(generation / f"toy__hybrid__r{repeat}.jsonl", row("Q2", 1.0, "multi-hop"))
    return tmp_path


def table_of(loaded, builds=None):
    rows = summary_generation.generation_table(loaded, builds or {})
    return {(r["arm"], r["questions"]): r for r in rows}


def test_a_retried_question_counts_once_and_an_unanswered_one_is_reported(raw):
    loaded = summary_generation.load_generation()
    assert sorted(loaded.runs["toy", "dense"][0]) == ["Q1", "Q2", "U1"]
    assert {key: sorted(ids) for key, ids in loaded.unanswered.items()} == {
        ("toy", "dense"): ["Q3"], ("toy", "hybrid"): []}


def test_a_question_never_answered_in_any_repeat_counts_as_wrong(raw):
    table = table_of(summary_generation.load_generation())
    dense = table["dense", "answerable"]
    # Q1 scores 1 then 0 (mean 0.5), Q2 scores 0 twice, Q3 never answered: 0.5 / 3
    assert (dense["n"], dense["repeats"], dense["em"], dense["f1"]) == (3, 2, 0.1667, 0.1667)
    assert (dense["unanswered"], dense["unresolved_errors"]) == (1, 1)
    assert (table["dense", "multi-hop"]["n"], table["dense", "multi-hop"]["unanswered"]) == (2, 1)
    assert table["dense", "factoid"]["unanswered"] == 0
    # repeat 0: Q1 1, Q2 0, Q3 0 (1/3); repeat 1: Q1 0, Q2 0 (Q3 was not tried again)
    assert dense["em_sd_runs"] == 0.2357


def test_a_question_only_interrupted_is_not_counted_as_wrong_but_its_spend_is(raw):
    generation = raw / "raw" / "generation"
    append_row(generation / "toy__hybrid__r0.jsonl", failure("Q3", 0.4, "multi-hop") | {
        "error": "CancelledError", "interrupted": True})
    loaded = summary_generation.load_generation()
    assert loaded.unanswered["toy", "hybrid"] == {}
    hybrid = table_of(loaded)["hybrid", "answerable"]
    # Q1 and Q2 are right in both repeats; Q3 was stopped from outside, not answered wrong
    assert (hybrid["n"], hybrid["em"], hybrid["unanswered"]) == (2, 1.0, 0)
    costs = {r["repeat"]: r for r in summary_costs.answer_costs(loaded) if r["arm"] == "hybrid"}
    assert costs[0]["usd"] == 0.42  # two answers at $0.01 and the $0.40 the interruption paid


def test_the_table_averages_repeats_per_question_and_shows_run_to_run_spread(raw):
    table = table_of(summary_generation.load_generation())
    dense = table["dense", "answerable"]
    # per question attempt, failed attempts included: r0 Q1 0.01, Q2 0.004 + 0.01,
    # Q3 0.005; r1 Q1 0.01, Q2 0.01 -> 0.049 over 5 attempts
    assert dense["usd_per_question"] == 0.0098
    assert (dense["input_tokens"], dense["output_tokens"], dense["llm_calls"]) == (1200, 24, 1.2)
    assert dense["recall@5"] == 1.0  # only the row that retrieved something counts
    assert dense["p50_s"] == 1.0 and dense["p95_s"] > 2.5
    assert table["dense", "multi-hop"]["em"] == 0.0
    assert (table["dense", "unanswerable"]["em"], table["dense", "unanswerable"]["abstained"]) == (
        0.5, 0.5)
    assert table["dense", "unanswerable"]["declined_correctly"] == 0.5
    assert table["dense", "answerable"]["declined_correctly"] is None
    assert table["hybrid", "answerable"]["em_sd_runs"] == 0.0


def test_parsed_answers_and_replies_cut_at_max_tokens_are_reported(raw):
    path = raw / "raw" / "generation" / "toy__bm25__r0.jsonl"
    append_row(path, row("Q1", 1.0))
    append_row(path, row("Q2", 0.0, parsed=False, truncated=True, stop_reason="max_tokens"))
    append_row(path, row("Q3", 0.0, parsed=False))
    bm25 = table_of(summary_generation.load_generation())["bm25", "answerable"]
    assert (bm25["parsed"], bm25["truncated"]) == (0.3333, 1)


def test_text2sql_declines_after_a_failed_query_are_not_counted_as_correct(raw):
    path = raw / "raw" / "generation" / "toy__text2sql__r0.jsonl"
    failed = {"query_failed": True, "error": "OperationalError: no such column"}
    append_row(path, row("U1", 1.0, "unanswerable", "none", 1.0, trace=failed))
    append_row(path, row("U2", 1.0, "unanswerable", "none", 1.0, trace={"query_failed": False}))
    append_row(path, row("Q1", 0.0, abstained=1.0, trace=failed))
    table = table_of(summary_generation.load_generation())
    none = table["text2sql", "unanswerable"]
    assert (none["em"], none["abstained"], none["declined_correctly"]) == (1.0, 1.0, 0.5)
    assert (none["query_failed"], table["text2sql", "answerable"]["query_failed"]) == (1, 1)
    assert table["dense", "answerable"]["query_failed"] is None  # dense writes no SQL


def test_agents_report_evidence_shown_and_tool_calls_instead_of_rank_metrics(raw):
    path = raw / "raw" / "generation" / "toy__agentic_vault__r0.jsonl"
    append_row(path, row("Q1", 1.0, ranked=False, evidence_shown=1.0, tool_calls=3,
                         notes_shown=4))
    append_row(path, row("Q2", 0.0, ranked=False, evidence_shown=0.5, tool_calls=5,
                         notes_shown=2))
    table = table_of(summary_generation.load_generation())
    agent = table["agentic_vault", "answerable"]
    assert (agent["recall@5"], agent["evidence_shown"], agent["tool_calls"],
            agent["notes_shown"]) == (None, 0.75, 4.0, 3.0)
    assert (table["dense", "answerable"]["evidence_shown"],
            table["dense", "answerable"]["tool_calls"]) == (None, None)


def test_the_graph_build_is_shown_next_to_kg_rag(raw):
    append_row(raw / "raw" / "generation" / "toy__kg_rag__r0.jsonl", row("Q1", 1.0))
    table = table_of(summary_generation.load_generation(), {"toy": 0.25})
    assert table["kg_rag", "answerable"]["one_off_usd"] == 0.25
    assert table["dense", "answerable"]["one_off_usd"] is None


def test_arms_are_compared_with_the_baseline_on_shared_questions(raw):
    pairs = summary_generation.generation_pairs(summary_generation.load_generation())
    overall = next(p for p in pairs if p["questions"] == "answerable" and p["metric"] == "em")
    assert (overall["arm"], overall["against"], overall["n"], overall["diff"]) == (
        "hybrid", "dense", 2, 0.75)
    assert not any(p["questions"] == "unanswerable" for p in pairs)  # hybrid never ran them


def test_a_question_an_arm_never_answered_is_paired_as_wrong(raw):
    append_row(raw / "raw" / "generation" / "toy__hybrid__r0.jsonl",
               failure("Q3", 0.001, "multi-hop"))
    pairs = summary_generation.generation_pairs(summary_generation.load_generation())
    overall = next(p for p in pairs if p["questions"] == "answerable" and p["metric"] == "em")
    # hybrid Q1 1, Q2 1, Q3 0 against dense Q1 0.5, Q2 0, Q3 0
    assert (overall["n"], overall["diff"]) == (3, 0.5)


def test_costs_sum_every_recorded_row_failed_ones_included(raw):
    loaded = summary_generation.load_generation()
    costs = {(c["stage"], c["arm"], c["repeat"]): c for c in summary_costs.answer_costs(loaded)}
    dense = costs["answers", "dense", 0]
    # three good rows at 0.01 and two failed attempts at 0.004 and 0.005
    assert (dense["questions"], dense["usd"], dense["failed_rows"], dense["failed_usd"]) == (
        3, 0.039, 2, 0.009)
    assert (dense["llm_calls"], dense["cache_read_tokens"], dense["model"]) == (5, 4500, "fake")
    assert costs["answers", "dense", 1]["usd"] == 0.03


def test_the_cost_table_adds_the_graph_build_and_the_judge(raw):
    triples = raw / "raw" / "kg" / "toy__triples.jsonl"
    append_row(triples, {"chunk": 0, "id": "A#0", "call": call(0.003), "usd": 0.003,
                         "triples": []})
    append_row(triples, {"chunk": 1, "id": "B#0", "call": call(0.002), "usd": 0.002,
                         "error": "parse failure: nothing parsed"})
    append_row(triples, {"chunk": 2, "error": "TimeoutError: x"})
    judge = raw / "raw" / "judge" / "toy__dense__r0__gpt-5.4-nano.jsonl"
    judged(judge, "Q1", answer_accuracy=1.0)
    append_row(judge, {"id": "Q2", "type": "factoid", "scores": {"answer_accuracy": None},
                       "errors": {"answer_accuracy": "RuntimeError: x"}, "usd": 0.001})
    judged(judge, "Q2", answer_accuracy=0.0)
    table = summary_costs.cost_table(summary_generation.load_generation(),
                                     summary_judge.load_judged())
    by_stage = {(c["stage"], c["arm"], c["repeat"]): c for c in table}
    graph = by_stage["graph build", "kg_rag", None]
    assert (graph["corpus"], graph["usd"], graph["llm_calls"], graph["questions"]) == (
        "toy", 0.005, 2, None)
    judging = by_stage["judge", "dense", 0]
    assert (judging["model"], judging["questions"], judging["usd"]) == ("gpt-5.4-nano", 2, 0.005)
    # 0.039 + 0.03 (dense) + 0.04 (hybrid) + 0.005 (graph) + 0.005 (judge)
    assert round(sum(c["usd"] for c in table), 4) == 0.119
    assert summary_costs.graph_builds() == {"toy": 0.005}
    summary_generation.main()
    names = sorted(p.name for p in (raw / "summary").iterdir())
    assert names == ["costs.csv", "generation.csv", "generation_vs_dense.csv"]


def judged(path, i, **scores):
    append_row(path, {"id": i, "type": "factoid", "scores": scores, "errors": {}, "usd": 0.002})


def test_ragas_means_ignore_unscored_rows_and_count_them(raw):
    folder = raw / "raw" / "judge"
    nano = folder / "toy__dense__r0__gpt-5.4-nano.jsonl"
    append_row(nano, {"id": "Q1", "type": "factoid", "scores": {"faithfulness": None},
                      "errors": {"faithfulness": "RuntimeError: x"}, "usd": 0.001})
    judged(nano, "Q1", faithfulness=1.0, answer_accuracy=1.0)   # the retry fills it in
    judged(nano, "Q2", faithfulness=0.5, answer_accuracy=0.0)
    judged(nano, "U1", faithfulness=None, answer_accuracy=0.25)
    table = {r["metric"]: r for r in summary_judge.ragas_table(summary_judge.load_judged())}
    # the metrics planned for Q1 and Q2 but never graded get a line too (R1)
    assert sorted(table) == ["answer_accuracy", "answer_relevancy", "context_precision",
                             "context_recall", "faithfulness"]
    assert [(table[m]["n"], table[m]["planned"], table[m]["complete"], table[m]["mean"])
            for m in ("answer_relevancy", "context_precision", "context_recall")] == [
        (0, 2, False, None)] * 3
    assert (table["faithfulness"]["n"], table["faithfulness"]["mean"]) == (2, 0.75)
    assert table["faithfulness"]["not_scored"] == 1
    assert table["answer_accuracy"]["n"] == 3
    # every attempt was paid for, the failed one included: 0.001 + 3 * 0.002
    assert table["faithfulness"]["judge_usd"] == 0.007
    assert (table["faithfulness"]["answers"], table["faithfulness"]["gave_up"]) == (3, 0)


def test_an_interrupted_grade_counts_its_spend_but_not_as_an_answer_judged(raw):
    nano = raw / "raw" / "judge" / "toy__dense__r0__gpt-5.4-nano.jsonl"
    judged(nano, "Q1", faithfulness=1.0)
    judged(nano, "Q2", faithfulness=0.5)
    append_row(nano, {"id": "Q3", "type": "factoid", "scores": {}, "errors": {},
                      "interrupted": "CancelledError", "usd": 0.2})
    table = {r["metric"]: r for r in summary_judge.ragas_table(summary_judge.load_judged())}
    faithfulness = table["faithfulness"]  # the other metrics planned get lines with n 0 (R1)
    assert (faithfulness["n"], faithfulness["answers"]) == (2, 2)
    assert faithfulness["judge_usd"] == 0.204  # 2 x $0.002 graded, $0.20 paid before the stop


def test_a_metric_graded_on_a_sample_shows_its_own_n_beside_the_answers_judged(raw):
    folder = raw / "raw" / "judge"
    path = folder / "musique__long_context__r0__gpt-5.4-nano.jsonl"
    judged(path, "Q1", answer_accuracy=1.0, faithfulness=0.5)
    judged(path, "Q2", answer_accuracy=0.0)
    judged(path, "Q3", answer_accuracy=0.5)
    table = {r["metric"]: r for r in summary_judge.ragas_table(summary_judge.load_judged())}
    assert {r["corpus"] for r in table.values()} == {"musique"}
    assert (table["faithfulness"]["n"], table["faithfulness"]["answers"]) == (1, 3)
    assert (table["answer_accuracy"]["n"], table["answer_accuracy"]["answers"]) == (3, 3)


def test_a_metric_retried_only_where_it_failed_is_merged_into_the_earlier_scores(raw):
    path = raw / "raw" / "judge" / "toy__dense__r0__gpt-5.4-nano.jsonl"
    append_row(path, {"id": "Q1", "type": "factoid", "usd": 0.002,
                      "scores": {"answer_accuracy": 1.0, "context_recall": None},
                      "errors": {"context_recall": "RuntimeError: x"}})
    for _ in range(2):
        append_row(path, {"id": "Q1", "type": "factoid", "usd": 0.001,
                          "scores": {"context_recall": None},
                          "errors": {"context_recall": "RuntimeError: x"}})
    table = {r["metric"]: r for r in summary_judge.ragas_table(summary_judge.load_judged())}
    assert (table["answer_accuracy"]["n"], table["answer_accuracy"]["mean"]) == (1, 1.0)
    assert (table["context_recall"]["n"], table["context_recall"]["not_scored"],
            table["context_recall"]["gave_up"]) == (0, 1, 1)
    assert table["context_recall"]["judge_usd"] == 0.004


def test_two_judges_are_compared_on_the_answers_both_scored(raw):
    folder = raw / "raw" / "judge"
    for i, (small, large) in enumerate([(1.0, 1.0), (0.5, 0.75), (0.0, 0.25), (0.25, 0.0)]):
        judged(folder / "toy__dense__r0__gpt-5.4-nano.jsonl", f"Q{i}", answer_accuracy=small)
        judged(folder / "toy__dense__r0__gpt-5.4-mini.jsonl", f"Q{i}", answer_accuracy=large)
    judged(folder / "toy__dense__r0__gpt-5.4-nano.jsonl", "Q9", answer_accuracy=1.0)  # one judge only
    (line,) = summary_judge.judge_agreement(summary_judge.load_judged())
    assert (line["judge_a"], line["judge_b"], line["metric"], line["n"]) == (
        "gpt-5.4-mini", "gpt-5.4-nano", "answer_accuracy", 4)
    assert line["mean_abs_diff"] == 0.1875
    assert line["spearman"] == 0.8


def test_the_judge_is_checked_against_exact_match(raw):
    folder = raw / "raw" / "judge"
    judged(folder / "toy__dense__r0__gpt-5.4-nano.jsonl", "Q1", answer_accuracy=1.0)   # em 1
    judged(folder / "toy__dense__r0__gpt-5.4-nano.jsonl", "Q2", answer_accuracy=0.75)  # em 0
    judged(folder / "toy__dense__r0__gpt-5.4-nano.jsonl", "U1", answer_accuracy=0.0)   # em 1
    runs = summary_generation.load_generation().runs
    (line,) = summary_judge.accuracy_vs_exact_match(summary_judge.load_judged(), runs)
    assert line == {"judge": "gpt-5.4-nano", "n": 3, "agree": 0.3333, "judge_yes_em_no": 1,
                    "judge_no_em_yes": 1}
    summary_judge.main()
    assert (raw / "summary" / "ragas.csv").exists()
    assert (raw / "summary" / "judge_vs_exact_match.csv").exists()

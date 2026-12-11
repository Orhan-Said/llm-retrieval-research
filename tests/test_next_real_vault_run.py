"""The real-vault runner on the four-note toy bench: rows keep the keys of the main
runner's rows, passage recall reads offsets, rows land only in the follow-up's own
folder, and the reproduction stops when bm25 does not give the published rows back."""

import argparse
import hashlib
import json

import pytest
from toy import fake_embed

from lrr import run_retrieval
from lrr.next import common
from lrr.next.real_vault import final, passage, run
from lrr.retrieval import methods
from lrr.retrieval.methods import Retrieved

V1 = {"code": "aaaa111111", "commit": "abc1234"}
QUESTIONS = [
    {"id": "Q1", "type": "factoid", "subtype": "note/fact", "family": "factoid",
     "question": "kiwi", "evidence": [["Beta"]], "answer_in_code": False},
    {"id": "Q2", "type": "multi-hop", "subtype": "link/hop", "family": "multi-hop",
     "question": "mango", "evidence": [["Gamma"], ["Delta"]], "answer_in_code": False},
]


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RAW_NEXT", tmp_path / "raw" / "next")
    monkeypatch.setattr(common, "SUMMARY", tmp_path / "summary")
    monkeypatch.setattr(common, "PUBLISHED_RETRIEVAL", tmp_path / "published")
    return tmp_path


def spans_of(index):
    def at(note, text):
        start = index.docs[note].index(text)
        return (note, text, start, start + len(text))
    return {"Q1": [[at("Beta", "bananas and kiwi")]],
            "Q2": [[at("Gamma", "mango shortage")], [at("Delta", "Delta wrote")]]}


def test_a_row_has_the_main_runners_keys_plus_this_follow_ups(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(run_retrieval, "ROOT", tmp_path / "elsewhere")
    published = run_retrieval.run(bench.index, "bm25", methods.bm25, QUESTIONS, "fake")
    rows = run.run_pass(bench.index, "bm25", methods.bm25, QUESTIONS, dict(V1),
                        spans_of(bench.index))
    added = {"family", "answer_in_code", "shown_passage_recall@5", "passage_groups",
             "groups", "unlocated_contexts", "code", "commit"}
    assert set(rows[0]) == set(published[0]) | added
    assert [r["shown_passage_recall@5"] for r in rows] == [1.0, 0.5]
    assert [(r["passage_groups"], r["groups"]) for r in rows] == [(1, 1), (2, 2)]
    graph = run.run_pass(bench.index, "graph_expand", methods.make_graph_expand(),
                         QUESTIONS, dict(V1))
    assert {"pool_beyond_seeds", "seed_recall", "linked_recall", "pool_recall",
            "pool_chunks", "trace"} <= set(graph[0])
    seeds, pool = graph[0]["trace"]["seeds"], graph[0]["trace"]["pool"]
    assert graph[0]["pool_beyond_seeds"] == len(set(pool) - set(seeds))


def test_passage_recall_needs_half_of_a_span_in_a_shown_context():
    docs = {"A": "x" * 50 + "the answer is here" + "y" * 50, "B": "other"}
    span = [("A", "the answer is here", 50, 68)]
    half = Retrieved(["A"], ["[A]\n" + docs["A"][59:80]], context_docs=["A"])
    less = Retrieved(["A"], ["[A]\n" + docs["A"][60:80]], context_docs=["A"])
    lost = Retrieved(["A"], ["[A]\nnot in the note"], context_docs=["A"])
    assert passage.passage_recall(half, [span], docs)["shown_passage_recall@5"] == 1.0
    assert passage.passage_recall(less, [span], docs)["shown_passage_recall@5"] == 0.0
    assert passage.passage_recall(lost, [span], docs)["unlocated_contexts"] == 1
    moved = {"A": "z" * 10 + docs["A"]}
    assert passage.locate(moved["A"], span[0]) == (60, 78)
    assert passage.locate("gone", span[0]) is None


def test_stored_spans_must_still_match_the_corpus(tmp_path):
    from next_real_vault_toy import write_folder

    from lrr.next.real_vault import notes

    rv = notes.load_real_vault(write_folder(tmp_path))
    text = rv.raw["B"][5:12]
    good = {"id": "T1", "spans": [[{"note": "B", "start": 5, "end": 12,
                                    "sha256": hashlib.sha256(text.encode()).hexdigest()}]]}
    assert passage.group_spans(good, rv) == [[("B", text, 5, 12)]]
    bad = {"id": "T1", "spans": [[{"note": "B", "start": 5, "end": 12, "sha256": "0" * 64}]]}
    with pytest.raises(ValueError, match="no longer matches"):
        passage.group_spans(bad, rv)
    back = {"id": "T2", "spans": None, "source_notes": ["B"], "evidence": [["A"]]}
    ((note, link, start, _),) = passage.group_spans(back, rv)[0]
    assert (note, link) == ("A", "[[b|the second]]")
    assert rv.raw["A"][start:].startswith("[[b|the second]]")


def test_the_index_builder_refuses_notes_the_vault_does_not_hold(bench, monkeypatch):
    monkeypatch.setattr(run, "embed", fake_embed)
    vault = bench.index.vault
    with pytest.raises(ValueError, match="hold different notes"):
        run.build_index_from("toy", {"Alpha": "a"}, vault, 256, 32, "fake")
    with pytest.raises(ValueError, match="notes without a chunk: Delta"):
        run.build_index_from("toy", {**bench.index.docs, "Delta": ""}, vault, 256, 32, "fake")
    built = run.build_index_from("toy", bench.index.docs, vault, 256, 32, "fake")
    assert [c.doc for c in built.chunks] == ["Alpha", "Beta", "Gamma", "Delta"]


def test_sweep_conditions_hold_one_matched_pair_each(bench):
    names = run.registry_for("toy", bench.index.docs, bench.index.vault, "fake", "b160")
    assert sorted(names) == ["graph_expand_b160", "hybrid_rerank_p160"]
    assert (run.budget_of("graph_expand_b320"), run.budget_of("hybrid_rerank_p80")) == (320, None)
    assert len(run.registry_for("toy", bench.index.docs, bench.index.vault, "fake",
                                "primary")) == 9


def publish(results, rows):
    folder = results / "published"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "toy__bm25__bge-base.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))


def test_reproduction_writes_its_row_then_stops_when_bm25_differs(bench, results):
    base = {**V1, "questions_sha": "q1"}
    rows = run.run_pass(bench.index, "bm25", methods.bm25, QUESTIONS, base)
    publish(results, [{**rows[0], **V1}, {**rows[1], **V1}])
    (line,) = final.reproduce(bench.index, QUESTIONS, {"bm25": lambda: methods.bm25}, base, None)
    assert (line["reproduces"], line["compared"], line["questions_sha_equal"]) == (True, 2, True)
    publish(results, [{**rows[0], "docs": ["Gamma"], "code": "old", "commit": "f9fa81e"},
                      {**rows[1], "code": "old", "commit": "f9fa81e"}])
    with pytest.raises(SystemExit, match="bm25 did not reproduce"):
        final.reproduce(bench.index, QUESTIONS, {"bm25": lambda: methods.bm25}, base, None)
    (written,) = common.read_rows("real_vault", "reproduction")
    assert (written["reproduces"], written["differing"], written["published_code"]) == (
        False, "Q1", "old")
    folder = results / "raw" / "next" / "real_vault"
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*.jsonl")) == [
        "reproduce/toy__bm25.jsonl", "reproduction.jsonl"]


def never(name):
    def build():
        raise AssertionError(f"{name} ran after bm25 failed to reproduce")
    return build


def test_reproduction_stops_right_after_bm25_before_the_other_methods(bench, results):
    base = {**V1, "questions_sha": "q1"}
    rows = run.run_pass(bench.index, "bm25", methods.bm25, QUESTIONS, base)
    publish(results, [{**rows[0], "docs": ["Gamma"], "code": "old", "commit": "f9fa81e"},
                      {**rows[1], "code": "old", "commit": "f9fa81e"}])
    factories = {"bm25": lambda: methods.bm25, "dense": never("dense")}
    with pytest.raises(SystemExit, match="bm25 did not reproduce"):
        final.reproduce(bench.index, QUESTIONS, factories, base, None)
    assert [r["method"] for r in common.read_rows("real_vault", "reproduction")] == ["bm25"]


def test_pool_input_counts_the_top_five_lists_that_came_back(tmp_path):
    (tmp_path / "pool").mkdir()
    (tmp_path / "pool" / "v1_top5.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        {"id": "T01", "method": "bm25", "top5": ["A", "B", "C", "D", "E"], "code": "c1"},
        {"id": "T02", "method": "bm25", "top5": ["C"], "code": "c1"},
        {"id": "T01", "method": "dense", "top5": ["B"], "code": "c2"}]))
    now = {"bm25": [{"id": "T01", "docs": ["A", "B", "C", "D", "E", "F"]},
                    {"id": "T02", "docs": ["D"]},
                    {"id": "T03", "docs": ["E"]}],
           "dense": [{"id": "T01", "docs": ["B", "A"]}]}
    assert final._pool_rows(now, tmp_path) == [
        {"kind": "pool_input", "corpus": "tasks-docs", "method": "bm25", "pool_questions": 2,
         "pool_equal": 1, "pool_code": ["c1", "c2"]},
        {"kind": "pool_input", "corpus": "tasks-docs", "method": "dense", "pool_questions": 1,
         "pool_equal": 0, "pool_code": ["c1", "c2"]}]


def test_final_names_every_missing_input_before_any_stage_runs(tmp_path):
    questions, work = tmp_path / "q", tmp_path / "w"
    questions.mkdir()
    (questions / "tasks_docs_v1.jsonl").write_text("")
    assert final.missing_inputs(["figures"], questions, work) == []
    assert [p.name for p in final.missing_inputs(list(final.STAGES), questions, work)] == [
        "tasks_docs.jsonl", "tasks_docs_log.jsonl", "v1_top5.jsonl"]
    args = argparse.Namespace(stages=["power", "retrieval"], questions_dir=questions,
                              work=work)
    with pytest.raises(SystemExit, match="tasks_docs.jsonl, .*v1_top5.jsonl"):
        final.run_final(args)

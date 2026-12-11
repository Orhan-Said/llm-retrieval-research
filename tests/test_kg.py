import asyncio
import json

import numpy as np
import pytest
from langchain_core.messages import AIMessage
from toy import FakeAsk

from lrr.arms import kg, simple

ROWS = [
    {"chunk": 0, "id": "Alpha#0", "call": {"usd": 0.001, "seconds": 2.0, "fresh_input": 300,
                                           "cache_read": 0, "cache_write": 0, "output": 60},
     "triples": [{"subject": "Alpha", "relation": "depends_on", "object": "Gamma"},
                 {"subject": "Alpha", "relation": "led_by", "object": "Delta"}]},
    {"chunk": 2, "id": "Gamma#0", "call": {"usd": 0.002, "seconds": 1.0, "fresh_input": 200,
                                           "cache_read": 0, "cache_write": 0, "output": 40},
     "triples": [{"subject": "Gamma", "relation": "caused_by", "object": "mango shortage"}]},
    {"chunk": 1, "error": "RateLimitError: slow down"},
]


@pytest.fixture
def graph_files(tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "OUT", tmp_path / "kg")
    monkeypatch.setattr(kg, "embed", lambda texts, *a, **k: np.tile(
        np.array([1, 0, 0, 0], dtype=np.float32), (len(texts), 1)))
    path = kg.triples_path("toy")
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return path


# Chunks 1 (Beta) and 3 (Delta) parsed with no facts in them: covered, nothing to add.
EMPTY = [{"chunk": 1, "id": "Beta#0", "call": ROWS[0]["call"], "triples": []},
         {"chunk": 3, "id": "Delta#0", "call": ROWS[0]["call"], "triples": []}]


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def full_graph(graph_files):
    write(graph_files, ROWS + EMPTY)
    return graph_files


def test_stats_sum_the_build_cost_and_skip_failed_chunks(graph_files):
    assert kg.stats("toy") == {"chunks": 2, "triples": 3, "usd": 0.003, "seconds": 3.0,
                               "input_tokens": 500, "output_tokens": 100}


def test_entities_are_linked_by_name_and_facts_one_step_out_follow(bench, graph_files):
    graph = kg.Graph(bench.index)
    assert [f.text for f in graph.facts] == [
        "(Alpha) -[depends_on]-> (Gamma)", "(Alpha) -[led_by]-> (Delta)",
        "(Gamma) -[caused_by]-> (mango shortage)"]
    assert graph.linked("What does Alpha depend on?") == ["alpha"]
    assert graph.linked("Tell me about the mango shortage at Gamma") == ["mango shortage", "gamma"]
    picked = graph.around(["alpha"], np.array([1, 0, 0, 0], dtype=np.float32))
    assert picked == [0, 1, 2]  # two facts about Alpha, then the one reached through Gamma


def test_the_arm_shows_facts_first_and_then_the_passages_they_came_from(bench, full_graph,
                                                                         monkeypatch):
    fake = FakeAsk("ANSWER: mango shortage")
    monkeypatch.setattr(simple, "ask", fake)
    arm = kg.make_kg_rag(bench.index)
    outcome = asyncio.run(arm(bench, {"question": "Why did the thing Alpha depends on fail?"}))
    assert outcome.contexts[0].splitlines()[:2] == [
        "Facts from the knowledge graph:", "(Alpha) -[depends_on]-> (Gamma)  [from: Alpha]"]
    assert "(Gamma) -[caused_by]-> (mango shortage)  [from: Gamma]" in outcome.contexts[0]
    assert outcome.contexts[1].startswith("[Alpha]\n")
    assert outcome.docs == ["Alpha", "Gamma"]
    assert outcome.trace == {"entities": ["alpha"], "entities_dropped": [], "facts": 3,
                             "graph": {"partial": False, "chunks_covered": 4, "chunks": 4}}


def test_an_empty_graph_is_an_error_not_an_arm_that_finds_nothing(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "OUT", tmp_path / "empty")
    monkeypatch.setattr(kg, "embed", lambda texts, *a, **k: np.zeros((0, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="no triples yet"):
        kg.make_kg_rag(bench.index)


class FakeExtractor:
    def __init__(self):
        self.seen = []

    def with_structured_output(self, _schema, include_raw):
        assert include_raw
        return self

    async def ainvoke(self, messages):
        self.seen.append(messages[1][1])
        if "bananas" in messages[1][1]:
            raise TimeoutError("too slow")
        raw = AIMessage(content="", response_metadata={"usage": {
            "input_tokens": 100_000, "output_tokens": 0}})  # $0.01 a call
        return {"raw": raw, "parsed": kg.Extraction(triples=[
            kg.Triple(subject="A", relation="r", object="B")])}


def test_extraction_writes_one_row_per_chunk_and_resumes(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "OUT", tmp_path / "kg")
    model = FakeExtractor()
    monkeypatch.setattr(kg, "chat", lambda: model)
    spent = asyncio.run(kg.extract(bench.index, max_usd=10, concurrency=1))
    assert (spent["chunks"], spent["errors"]) == (3, 1)  # the Beta chunk timed out
    assert spent["usd"] == pytest.approx(0.03)
    assert model.seen[0].startswith("[Alpha]\n---\ntype: project")
    again = asyncio.run(kg.extract(bench.index, max_usd=10, concurrency=1))
    assert (again["chunks"], again["errors"]) == (0, 1)  # only the failed chunk is retried


def test_extraction_stops_at_the_spend_cap(bench, tmp_path, monkeypatch):
    monkeypatch.setattr(kg, "OUT", tmp_path / "kg")
    monkeypatch.setattr(kg, "chat", lambda: FakeExtractor())
    spent = asyncio.run(kg.extract(bench.index, max_usd=0.015, concurrency=1))
    # $0.01 a call: the second paid call crosses the cap, so the last chunk is not sent
    assert (spent["chunks"], spent["errors"]) == (2, 1)


def test_a_graph_that_misses_chunks_is_refused(bench, graph_files):
    # chunks 1 and 3 have no parsed extraction: chunk 1 only failed, chunk 3 never ran
    with pytest.raises(RuntimeError, match=r"covers 2 of 4 chunks \(missing: 1, 3\)"):
        kg.make_kg_rag(bench.index)


def test_a_partial_graph_runs_only_when_asked_and_every_row_says_so(bench, graph_files,
                                                                    monkeypatch):
    monkeypatch.setattr(simple, "ask", FakeAsk("ANSWER: Gamma"))
    arm = kg.make_kg_rag(bench.index, allow_partial=True)
    outcome = asyncio.run(arm(bench, {"question": "What does Alpha depend on?"}))
    assert outcome.trace["graph"] == {"partial": True, "chunks_covered": 2, "chunks": 4}


def test_a_parse_failure_does_not_cover_its_chunk(bench, full_graph):
    rows = [r for r in kg.read_rows(full_graph) if r["chunk"] != 3]
    write(full_graph, [*rows, {"chunk": 3, "id": "Delta#0", "error": "parse failure: bad json",
                               "call": ROWS[0]["call"], "usd": 0.001}])
    with pytest.raises(RuntimeError, match=r"covers 3 of 4 chunks \(missing: 3\)"):
        kg.make_kg_rag(bench.index)


def test_triples_stored_for_another_chunking_are_refused(bench, full_graph):
    rows = kg.read_rows(full_graph)
    write(full_graph, [{**r, "id": "Gamma#1"} if r.get("chunk") == 2 else r for r in rows])
    with pytest.raises(RuntimeError, match="chunk 2 is stored as Gamma#1 but the index has "
                                           "Gamma#0"):
        kg.make_kg_rag(bench.index)
    with pytest.raises(RuntimeError, match="chunk 2 is stored as Gamma#1"):
        asyncio.run(kg.extract(bench.index, max_usd=10))


def test_a_chunk_past_the_end_of_the_index_is_refused(bench, full_graph):
    write(full_graph, [*kg.read_rows(full_graph), {**EMPTY[0], "chunk": 9, "id": "Zeta#0"}])
    with pytest.raises(RuntimeError, match="chunk 9 is stored as Zeta#0 but the index has "
                                           "4 chunks"):
        kg.Graph(bench.index)


class Unparsed(FakeExtractor):
    """Every reply is paid for and none can be parsed into triples."""

    async def ainvoke(self, messages):
        self.seen.append(messages[1][1])
        raw = AIMessage(content="", response_metadata={"usage": {
            "input_tokens": 100_000, "output_tokens": 0}})  # $0.01 a call
        return {"raw": raw, "parsed": None, "parsing_error": ValueError("no tool call")}


def test_a_parse_failure_is_an_error_row_that_records_its_cost_and_is_retried(bench, tmp_path,
                                                                            monkeypatch):
    monkeypatch.setattr(kg, "OUT", tmp_path / "kg")
    monkeypatch.setattr(kg, "chat", lambda: Unparsed())
    spent = asyncio.run(kg.extract(bench.index, max_usd=10, concurrency=1))
    assert (spent["chunks"], spent["errors"]) == (0, 4)
    assert spent["usd"] == pytest.approx(0.04)
    row = kg.read_rows(kg.triples_path("toy"))[0]
    assert row["error"] == "parse failure: ValueError: no tool call"
    assert (row["chunk"], row["id"], row["usd"]) == (0, "Alpha#0", pytest.approx(0.01))
    model = FakeExtractor()
    monkeypatch.setattr(kg, "chat", lambda: model)
    again = asyncio.run(kg.extract(bench.index, max_usd=10, concurrency=1))
    assert (again["chunks"], again["errors"]) == (3, 1)  # all four retried; bananas times out
    assert len(model.seen) == 4


def test_the_build_cost_counts_every_paid_call_including_parse_failures(graph_files):
    write(graph_files, [*ROWS, {"chunk": 3, "id": "Delta#0", "error": "parse failure: x",
                                "call": {**ROWS[0]["call"], "usd": 0.004}, "usd": 0.004}])
    assert kg.build_cost("toy") == {"usd": pytest.approx(0.007), "calls": 3, "chunks": 2}


def entity_rows(facts: list[tuple[str, str]]) -> list[dict]:
    """One row per toy chunk; the facts all go on chunk 0."""
    triples = [{"subject": s, "relation": "r", "object": o} for s, o in facts]
    return [{"chunk": i, "id": f"{doc}#0", "call": ROWS[0]["call"],
             "triples": triples if i == 0 else []}
            for i, doc in enumerate(["Alpha", "Beta", "Gamma", "Delta"])]


def test_names_link_as_whole_words_not_inside_other_words(bench, graph_files):
    write(graph_files, entity_rows([("Platform Team", "2023"), ("team", "office")]))
    graph = kg.Graph(bench.index)
    assert graph.linked("Who runs the steam plant?") == []
    assert graph.linked("Which TEAM shares the office?") == ["office", "team"]
    assert graph.linked("What happened in 2023?") == ["2023"]
    assert graph.linked("What is ticket 120231 about?") == []
    assert graph.linked("Was the ratio 2023.5 or 1,2023?") == []
    # the longer name claims its words; "team" is linked only where it stands alone
    assert graph.linked("Where is the platform team?") == ["platform team"]
    assert graph.linked("Is the platform team a team?") == ["platform team", "team"]


def test_when_many_names_match_the_rarest_are_kept(bench, graph_files):
    fruit = ["kiwi", "mango", "lemon", "peach", "melon", "grape"]
    # kiwi is in 6 facts, mango in 5, ... grape in 1
    facts = [(name, f"thing {name} {n}") for i, name in enumerate(fruit) for n in range(6 - i)]
    write(graph_files, entity_rows(facts))
    graph = kg.Graph(bench.index)
    question = "Do kiwi, mango, lemon, peach, melon and grape grow together?"
    assert kg.MAX_LINKED == 4
    assert graph.matched(question) == ["grape", "lemon", "mango", "melon", "peach", "kiwi"]
    assert graph.linked(question) == ["grape", "melon", "peach", "lemon"]


def test_the_arm_records_which_names_it_linked_and_which_it_dropped(bench, graph_files,
                                                                     monkeypatch):
    fruit = ["kiwi", "mango", "lemon", "peach", "melon", "grape"]
    facts = [(name, f"thing {name} {n}") for i, name in enumerate(fruit) for n in range(6 - i)]
    write(graph_files, entity_rows(facts))
    monkeypatch.setattr(simple, "ask", FakeAsk("ANSWER: NOT_FOUND"))
    arm = kg.make_kg_rag(bench.index)
    outcome = asyncio.run(arm(bench, {"question": "Do kiwi, mango, lemon, peach, melon and "
                                                  "grape grow together?"}))
    assert outcome.trace["entities"] == ["grape", "melon", "peach", "lemon"]
    assert outcome.trace["entities_dropped"] == ["mango", "kiwi"]


def test_a_limited_extraction_takes_the_first_chunks_without_cutting_the_index(
        bench, full_graph, tmp_path, monkeypatch):
    model = FakeExtractor()
    monkeypatch.setattr(kg, "chat", lambda: model)
    # the graph already covers all four chunks: nothing to do, and no refusal
    assert asyncio.run(kg.extract(bench.index, max_usd=10, limit=2))["chunks"] == 0
    monkeypatch.setattr(kg, "OUT", tmp_path / "fresh")
    spent = asyncio.run(kg.extract(bench.index, max_usd=10, concurrency=1, limit=2))
    assert (spent["chunks"], spent["errors"]) == (1, 1)  # Beta (bananas) times out
    assert [m.split("\n")[0] for m in model.seen] == ["[Alpha]", "[Beta]"]

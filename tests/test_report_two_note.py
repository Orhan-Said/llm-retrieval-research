"""The report's table of which note of a two-note question each method ranks."""

import json

import pytest

from lrr.report import data as report_data
from lrr.report.two_note import two_note

QUESTIONS = [
    {"id": "L1", "type": "link-following", "subtype": "opaque/root_cause",
     "evidence": [["Project A"], ["INC-1001"]]},
    {"id": "L2", "type": "link-following", "subtype": "opaque/duration",
     "evidence": [["Project B"], ["INC-1002"]]},
    {"id": "L3", "type": "link-following", "subtype": "alias/resolved_by",
     "evidence": [["Log 2024-01-01 (A B)"], ["ADR-0007"]]},
    {"id": "L4", "type": "link-following", "subtype": "backlink/projects",
     "evidence": [["Project A"], ["Project B"]]},
    {"id": "F1", "type": "factoid", "subtype": "owner", "evidence": [["Project A"]]},
]


def row(question: str, docs: list[str], code: str = "abc") -> dict:
    return {"id": question, "corpus": "vault-S", "method": "bm25", "embedder": "bge-base",
            "docs": docs, "code": code}


def write(folder, name: str, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_the_start_note_and_the_answer_note_are_counted_apart(tmp_path):
    write(tmp_path, "vault-S__bm25__bge-base.jsonl", [
        # start note first, answer note sixth, two other incidents in the top five
        row("L1", ["Project A", "INC-1009", "INC-1008", "ADR-0001", "Team X", "INC-1001"]),
        # both in the top five, one other incident
        row("L2", ["INC-1002", "Project B", "INC-1007", "Team X", "Team Y"]),
        row("L3", ["ADR-0007", "ADR-0008", "Team X", "Team Y", "Team Z"], code="def"),
        row("L4", ["Project A", "Project B"]),
        row("F1", ["Project A"]),
    ])
    table = two_note(tmp_path, QUESTIONS)
    assert table == [
        {"corpus": "vault-S", "embedder": "bge-base", "method": "bm25",
         "questions": "link-following/alias", "n": 1, "start_top5": 0, "answer_top5": 1,
         "both_top5": 0, "neither_top5": 0, "lookalikes_top5": 1.0, "code": "def",
         # BM25 hands no pool to a reranker, so the pool columns stay empty
         "start_pool": None, "answer_pool": None, "lookalikes_pool": None},
        {"corpus": "vault-S", "embedder": "bge-base", "method": "bm25",
         "questions": "link-following/opaque", "n": 2, "start_top5": 2, "answer_top5": 1,
         "both_top5": 1, "neither_top5": 0, "lookalikes_top5": 1.5, "code": "abc",
         "start_pool": None, "answer_pool": None, "lookalikes_pool": None},
    ]


def reranked(question: str, docs: list[str], pool: list[str]) -> dict:
    return row(question, docs) | {"method": "hybrid_rerank", "trace": {"pool": pool}}


def test_the_pool_a_reranker_was_offered_is_counted_like_its_top_five(tmp_path):
    write(tmp_path, "vault-S__hybrid_rerank__bge-base.jsonl", [
        # start and answer offered, with one other incident beside them
        reranked("L1", ["Project A", "INC-1009"],
                 ["Project A", "INC-1009", "INC-1001", "Team X"]),
        # the start offered but not the answer, with two other incidents instead
        reranked("L2", ["INC-1007"], ["INC-1007", "Project B", "INC-1008", "Team Y"]),
    ])
    [opaque] = two_note(tmp_path, QUESTIONS)
    assert opaque == {
        "corpus": "vault-S", "embedder": "bge-base", "method": "hybrid_rerank",
        "questions": "link-following/opaque", "n": 2, "start_top5": 1, "answer_top5": 0,
        "both_top5": 0, "neither_top5": 1, "lookalikes_top5": 1.0, "code": "abc",
        "start_pool": 2, "answer_pool": 1, "lookalikes_pool": 1.5}


def test_rows_with_and_without_a_pool_in_one_file_are_refused(tmp_path):
    write(tmp_path, "vault-S__hybrid_rerank__bge-base.jsonl", [
        reranked("L1", ["Project A"], ["Project A", "INC-1001"]),
        row("L2", ["Project B"]) | {"method": "hybrid_rerank"},
    ])
    with pytest.raises(ValueError, match="hybrid_rerank on vault-S"):
        two_note(tmp_path, QUESTIONS)


def test_a_mix_of_pooled_and_unpooled_rows_is_refused_across_question_families(tmp_path):
    # every opaque row has a pool and every alias row none, so each family alone looks
    # consistent; the file as a whole holds rows of two kinds
    write(tmp_path, "vault-S__hybrid_rerank__bge-base.jsonl", [
        reranked("L1", ["Project A"], ["Project A", "INC-1001"]),
        row("L3", ["ADR-0007"]) | {"method": "hybrid_rerank"},
    ])
    with pytest.raises(ValueError, match="hybrid_rerank on vault-S"):
        two_note(tmp_path, QUESTIONS)


def test_a_file_without_two_note_questions_adds_no_row(tmp_path):
    write(tmp_path, "musique__bm25__bge-base.jsonl",
          [{"id": "2hop__1", "corpus": "musique", "method": "bm25", "embedder": "bge-base",
            "docs": ["p1"], "code": "abc"}])
    assert two_note(tmp_path, QUESTIONS) == []
    assert two_note(tmp_path / "absent", QUESTIONS) == []


def test_rows_written_by_two_versions_name_both(tmp_path):
    write(tmp_path, "vault-S__bm25__bge-base.jsonl",
          [row("L1", ["Project A"], code="abc"), row("L2", ["Project B"], code="xyz")])
    assert two_note(tmp_path, QUESTIONS)[0]["code"] == "abc|xyz"


def test_the_report_loads_the_table_and_checks_its_code_version(tmp_path):
    write(tmp_path / "raw" / "retrieval", "vault-S__bm25__bge-base.jsonl",
          [row("L015", ["Project Vluho", "INC-1083"], code="")])
    loaded = report_data.load(tmp_path)
    assert [(r["questions"], r["n"], r["both_top5"]) for r in loaded["two_note"]] == [
        ("link-following/opaque", 1, 1)]
    assert "two_note" in loaded["unstamped"]

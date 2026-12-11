"""The demo sheet: twelve real vault questions with made-up answers, written only to
the folder given, never under results/ or data/."""

import json

import pytest

from lrr.corpus import ROOT, load_questions
from lrr.next.judge_cal import demo
from lrr.next.judge_cal.frame import reference_sentences
from lrr.next.judge_cal.sheet import read_page

BASE = {"code": "aaaa111111", "commit": "abc1234", "at": "2026-12-09T10:00:00+00:00",
        "load1": 0.5}


def test_the_demo_picks_three_questions_per_type_and_long_multi_hop_references():
    chosen = demo.chosen_questions(load_questions("vault-S"))
    assert [q["type"] for q in chosen] == (["factoid"] * 3 + ["multi-hop"] * 3
                                           + ["cross-note"] * 3 + ["link-following"] * 3)
    assert [reference_sentences(q["reference"]) for q in chosen if q["type"] == "multi-hop"] == [
        3, 3, 3]


def test_near_misses_by_kind():
    assert demo.near_miss({"answer": ["A", "B", "C"], "answer_kind": "list"}) == "A, B"
    assert demo.near_miss({"answer": ["2024-01-15"], "answer_kind": "date"}) == "2024"
    assert demo.near_miss({"answer": ["4"], "answer_kind": "number"}) == "5"
    assert demo.near_miss({"answer": ["Zaetroth Office"], "answer_kind": "entity"}) == "Zaetroth"


def test_the_demo_sheet_and_key(tmp_path):
    page = demo.build_demo(tmp_path / "demo", base=BASE)
    data = read_page(page.read_text())
    assert len(data["cards"]) == 12
    assert sum(len(card["items"]) for card in data["cards"]) == 48
    key = [json.loads(line) for line in (page.parent / f"{data['sheet']}__key.jsonl")
           .read_text().splitlines()]
    assert len(key) == 48
    assert {row["arm"] for row in key} == {"demo_exact", "demo_sentence", "demo_near",
                                           "demo_other"}
    assert "demo_exact" not in page.read_text()
    exact = [row for row in key if row["arm"] == "demo_exact"]
    assert {row["em"] for row in exact} == {1.0}


@pytest.mark.parametrize("inside", ["results", "data", "results/x/y"])
def test_the_demo_refuses_the_studys_folders(inside):
    with pytest.raises(ValueError, match="never writes"):
        demo.build_demo(ROOT / inside, base=BASE)

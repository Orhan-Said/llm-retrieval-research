"""The grading page: it holds the texts to grade and nothing that names an arm, a
question id, a judge or a score, makes no request, and runs only its own script."""

import base64
import hashlib
import json
import re

import pytest
from next_judge_cal_toy import QUESTIONS, write_toy

from lrr.next.judge_cal import cards as cd
from lrr.next.judge_cal import frame as fr
from lrr.next.judge_cal import sheet as sh

SCRIPT = re.compile(r"<script(?P<attrs>[^>]*)>(?P<body>.*?)</script>", re.DOTALL)
STYLE = re.compile(r"<style[^>]*>(?P<body>.*?)</style>", re.DOTALL)


@pytest.fixture
def page(tmp_path):
    generation, judge = write_toy(tmp_path)
    frame = fr.load_frame(generation, judge, QUESTIONS)
    cards = cd.build_cards(frame.answers, frame.digest, "first")
    return cards, sh.render(cd.sheet_id(cards, "first"), cards, "first")


def b64(text: str) -> str:
    return base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def data_block(html: str) -> dict:
    blocks = [m for m in SCRIPT.finditer(html) if 'type="application/json"' in m["attrs"]]
    assert len(blocks) == 1
    return json.loads(blocks[0]["body"])


def test_the_page_names_no_arm_question_id_judge_or_score(page):
    _, html = page
    for word in ('"pa"', '"wa"', "judge-x", "judge-y", '"em"', '"score"', "retest",
                 "paired", "wide", *[f"TQ0{i}" for i in range(1, 10)]):
        assert word not in html, word


def test_cards_and_items_hold_exactly_the_texts(page):
    cards, html = page
    data = data_block(html)
    assert set(data) == {"sheet", "cards"}
    assert len(data["cards"]) == len(cards)
    for card in data["cards"]:
        assert set(card) == {"card", "question", "reference", "items"}
        for item in card["items"]:
            assert set(item) == {"item", "text"}


def test_the_policy_allows_only_the_pages_own_script_and_style(page):
    _, html = page
    scripts = [m for m in SCRIPT.finditer(html) if "application/json" not in m["attrs"]]
    styles = list(STYLE.finditer(html))
    assert len(scripts) == 1 and len(styles) == 1
    policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html)
    assert policy is not None
    assert "default-src 'none'" in policy[1]
    assert f"'sha256-{b64(scripts[0]['body'])}'" in policy[1]
    assert f"'sha256-{b64(styles[0]['body'])}'" in policy[1]
    for banned in ("<link", " src=", "http://", "https://", "onclick", "style=\""):
        assert banned not in html, banned


def test_a_text_cannot_close_the_data_block():
    item = cd.Item("t0123456789", "x </script><!-- & <b>", ("a0123456789",))
    card = cd.Card("c0123456789", "TQ01", "Q </script><!-- ?", "R.", (item,))
    html = sh.render("s0123456789ab", [card], "first")
    data = data_block(html)
    assert data["cards"][0]["question"] == "Q </script><!-- ?"
    assert data["cards"][0]["items"][0]["text"] == "x </script><!-- & <b>"


def test_two_renders_are_identical_and_the_rubric_is_shown(page):
    cards, html = page
    assert sh.render(cd.sheet_id(cards, "first"), cards, "first") == html
    assert "It does not need to repeat the steps" in html
    assert "results/raw/judge" in html
    assert "I have not looked at any judge score" in html
    retest = sh.render("s0123456789ab", cards, "retest")
    assert "I have not looked at my earlier grades" in retest

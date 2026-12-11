"""Cards, ids and key rows: how sampled answers become what a person grades, and the
key that maps each graded item back to its answer rows.

A card holds one question, its reference and the distinct answer texts to grade.
Answers from several arms to the same question share a card, and texts that are equal
after stripping are shown once, so one label covers every answer row behind them.
Ids are hashes of the seed, the frame, the question, the text and the sheet kind, never
of the arm, so an id gives nothing away; the mapping lives only in the key.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .frame import Answer, answer_key
from .settings import RUBRIC, RUBRIC_SHA, SEED


@dataclass(frozen=True)
class Item:
    item: str  # "t" and 10 hex digits
    text: str
    answers: tuple[str, ...]  # answer keys; never written to the page


@dataclass(frozen=True)
class Card:
    card: str  # "c" and 10 hex digits
    qid: str  # never written to the page
    question: str
    reference: str
    items: tuple[Item, ...]


def _hex(*parts: object, length: int = 10) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:length]


def card_id(qid: str, frame: str, kind: str, seed: int = SEED) -> str:
    return "c" + _hex(seed, frame, qid, kind)


def item_id(qid: str, text: str, frame: str, kind: str, seed: int = SEED) -> str:
    return "t" + _hex(seed, frame, qid, text, kind)


def _shuffled(things: list, label: str) -> list:
    """A seeded shuffle of things already in a fixed order; a new list."""
    out = list(things)
    random.Random(label).shuffle(out)
    return out


def _card(qid: str, question: str, reference: str, texts: Mapping[str, tuple[str, ...]],
          frame: str, kind: str, seed: int) -> Card:
    card = card_id(qid, frame, kind, seed)
    items = sorted((Item(item_id(qid, text, frame, kind, seed), text, keys)
                    for text, keys in texts.items()), key=lambda i: i.item)
    return Card(card, qid, question, reference,
                tuple(_shuffled(items, f"{seed}:{card}:items")))


def _ordered(cards: list[Card], kind: str, seed: int) -> list[Card]:
    return _shuffled(sorted(cards, key=lambda c: c.card), f"{seed}:{kind}:order")


def build_cards(answers: Sequence[Answer], frame: str, kind: str,
                seed: int = SEED) -> list[Card]:
    """One card per question, items in a seeded order, cards in a seeded order."""
    by_question: dict[str, list[Answer]] = {}
    for answer in answers:
        by_question.setdefault(answer.id, []).append(answer)
    cards = []
    for qid, group in by_question.items():
        texts: dict[str, tuple[str, ...]] = {}
        for answer in sorted(group, key=answer_key):
            text = answer.shown.strip()
            texts[text] = (*texts.get(text, ()), answer_key(answer))
        cards.append(_card(qid, group[0].question, group[0].reference, texts, frame, kind,
                           seed))
    return _ordered(cards, kind, seed)


def reissue(cards: Sequence[Card], frame: str, kind: str, seed: int = SEED) -> list[Card]:
    """The same texts and answer keys under new card and item ids and a new order."""
    fresh = [_card(c.qid, c.question, c.reference, {i.text: i.answers for i in c.items},
                   frame, kind, seed) for c in cards]
    return _ordered(fresh, kind, seed)


def page_cards(cards: Sequence[Card]) -> list[dict]:
    """Exactly what the page holds of each card."""
    return [{"card": c.card, "question": c.question, "reference": c.reference,
             "items": [{"item": i.item, "text": i.text} for i in c.items]} for c in cards]


def sheet_id(cards: Sequence[Card], kind: str) -> str:
    """'s' and 12 hex digits over the page's content, the rubric and the kind."""
    payload = json.dumps({"kind": kind, "rubric": RUBRIC, "cards": page_cards(cards)},
                         sort_keys=True, ensure_ascii=False)
    return "s" + hashlib.sha256(payload.encode()).hexdigest()[:12]


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


ANSWER_FIELDS = ("answer", "corpus", "arm", "repeat", "id", "type", "family", "answer_kind",
                 "reference_sentences", "seen", "abstained", "text_sha", "judges", "em",
                 "em_now", "gen_commit", "gen_code")
# Not in the design's key fields: the status table needs the frame's own counts, and a
# key row is the one record a sheet leaves of the frame it was drawn from.
FRAME_FIELDS = ("frame_rows", "frame_error_rows", "frame_unjudged")


def answer_fields(answer: Answer) -> dict:
    """What a key row records of one answer, the judge scores as they were when the
    sample was drawn."""
    return {"answer": answer_key(answer), "corpus": answer.corpus, "arm": answer.arm,
            "repeat": answer.repeat, "id": answer.id, "type": answer.type,
            "family": answer.family, "answer_kind": answer.answer_kind,
            "reference_sentences": answer.reference_sentences, "seen": answer.seen,
            "abstained": answer.abstained, "text_sha": text_sha(answer.shown.strip()),
            "judges": dict(answer.judges), "em": answer.em, "em_now": answer.em_now,
            "gen_commit": answer.gen_commit, "gen_code": answer.gen_code}


def key_rows(cards: Sequence[Card], parts: Mapping[str, str], fields: Mapping[str, dict],
             sheet: str, frame: str, kind: str, of_sheet: str | None, base: dict,
             record: Mapping[str, object],
             extra: Mapping[str, object] | None = None) -> list[dict]:
    """One row per answer row behind each item, in card and item order. `fields`
    maps an answer key to its answer_fields; `base` is the pass's run_base and
    `record` the settings the sheet was drawn under (settings.settings_record)."""
    rows = []
    for card in cards:
        for item in card.items:
            for key in item.answers:
                rows.append({"sheet": sheet, "kind": kind, "of_sheet": of_sheet,
                             "frame": frame, "item": item.item, "card": card.card,
                             "part": parts[key], **fields[key], "rubric_sha": RUBRIC_SHA,
                             "settings": dict(record), **(extra or {}), **base})
    return rows


def cards_from_page(page: dict, key: Sequence[dict]) -> list[Card]:
    """The cards of a built sheet, from its page data and its key."""
    answers: dict[str, list[str]] = {}
    qids: dict[str, str] = {}
    for row in key:
        answers.setdefault(row["item"], []).append(row["answer"])
        qids[row["card"]] = row["id"]
    return [Card(c["card"], qids[c["card"]], c["question"], c["reference"],
                 tuple(Item(i["item"], i["text"], tuple(answers[i["item"]]))
                       for i in c["items"])) for c in page["cards"]]


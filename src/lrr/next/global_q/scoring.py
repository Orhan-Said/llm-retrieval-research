"""Scores of one answer to a global question, and the item matcher they rest on.

List, ranking, theme and the GC10/GC11/GD03 answers name items of closed vocabularies
(`facts.VOCABS`). Plain token F1 at 0.6 rejected correct short forms ("retry storm"
scores 0.571 against its entry), and summaries paraphrase where the long-context arm
can copy, so that matcher favoured long context. `match_item` therefore tries, in
order: (1) equal tokens; (2) the item's tokens are a subset of exactly one entry's;
(3) for items of two or more tokens, the entry with the highest token F1, if that F1
reaches the threshold and leads the second-best entry by MATCH_MARGIN. Tokens are
`lrr.metrics.normalise` words with a light plural fold (a word longer than three
letters loses a final "s"), on both sides. Mode "exact" applies step 1 only; the
sweep modes change the threshold of step 3 only.

`primary` in [0, 1]: exact match for number, entity and text; vocab_f1 for list and
theme; max(0, Kendall tau-b) for ranking. An abstention or a missing ANSWER line
scores 0, because every question has an answer.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import cast

from scipy.stats import kendalltau

from lrr.metrics import ABSTAIN, find_number, normalise, score_answer, split_list
from lrr.next.global_q.facts import VOCABS
from lrr.next.global_q.settings import MATCH_F1, MATCH_MARGIN, MATCH_SWEEP

Mode = str | float
PARENTHESES = re.compile(r"\([^)]*\)")
EMPTY = {"em": None, "f1": None, "vocab_f1": None, "tau_b": None, "top1": None,
         "rel_err": None, "within10": None, "matched": [], "unmatched": []}
# A float tolerance on the margin, so that a lead of exactly 0.1 counts as 0.1.
EPSILON = 1e-9


def tokens(text: str) -> list[str]:
    return [word[:-1] if len(word) > 3 and word.endswith("s") else word
            for word in normalise(text).split()]


def _f1(left: list[str], right: list[str]) -> float:
    common = sum((Counter(left) & Counter(right)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(left), common / len(right)
    return 2 * precision * recall / (precision + recall)


def match_item(item: str, vocab: tuple[str, ...], mode: Mode = MATCH_F1) -> str | None:
    """The vocabulary entry an answer item names, or None."""
    words = tokens(PARENTHESES.sub(" ", item))
    if not words:
        return None
    entries = [(entry, tokens(entry)) for entry in vocab]
    for entry, entry_words in entries:
        if entry_words == words:
            return entry
    if mode == "exact":
        return None
    within = [entry for entry, entry_words in entries if set(words) <= set(entry_words)]
    if len(within) == 1:
        return within[0]
    if len(words) < 2:
        return None
    ranked = sorted(((_f1(words, entry_words), entry) for entry, entry_words in entries),
                    key=lambda pair: -pair[0])
    best, entry = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.0
    if best >= float(mode) and best - second >= MATCH_MARGIN - EPSILON:
        return entry
    return None


def items(answer: str) -> list[str]:
    """The answer's items: text in parentheses removed, then `lrr.metrics.split_list`."""
    return split_list(PARENTHESES.sub(" ", answer))


def _mapped(answer: str, vocab: tuple[str, ...], mode: Mode) -> tuple[list[str], list[str]]:
    """The entries named, in order and without repeats, and the items that named none."""
    found = items(answer)
    entries = [match_item(item, vocab, mode) for item in found]
    matched = list(dict.fromkeys(entry for entry in entries if entry))
    unmatched = [item for item, entry in zip(found, entries, strict=True) if entry is None]
    return matched, unmatched


def vocab_f1(answer: str, truth: list[str], vocab: tuple[str, ...],
             mode: Mode = MATCH_F1) -> dict:
    """F1 over mapped sets; an unmatched item counts as predicted and wrong."""
    matched, unmatched = _mapped(answer, vocab, mode)
    predicted = len(matched) + len(unmatched)
    hits = len(set(matched) & set(truth))
    f1 = 0.0 if hits == 0 else 2 * hits / (predicted + len(truth))
    return {"vocab_f1": f1, "em": float(not unmatched and set(matched) == set(truth)),
            "matched": matched, "unmatched": unmatched}


def tau_b(answer: str, counts: dict[str, int], vocab: tuple[str, ...],
          mode: Mode = MATCH_F1) -> dict:
    """Kendall tau-b between the truth counts and the predicted positions (first item
    highest), every item the answer leaves out tied at the bottom. None when the answer
    ranks nothing, since tau-b is then undefined."""
    matched, unmatched = _mapped(answer, vocab, mode)
    named = [entry for entry in matched if entry in counts]
    position = {entry: len(named) - i for i, entry in enumerate(named)}
    truth = [counts[item] for item in counts]
    predicted = [position.get(item, 0) for item in counts]
    statistic = float(cast("float", kendalltau(truth, predicted)[0])) if named else math.nan
    top = max(counts.values())
    return {"tau_b": None if math.isnan(statistic) else statistic,
            "top1": float(bool(named) and counts[named[0]] == top),
            "matched": matched, "unmatched": unmatched}


def primary(scores: dict, kind: str) -> float:
    if kind in ("list", "theme"):
        return float(scores["vocab_f1"] or 0.0)
    if kind == "ranking":
        return max(0.0, float(scores["tau_b"] or 0.0))
    return float(scores["em"] or 0.0)


def _number(answer: str, truth: list[str]) -> dict:
    value, wanted = find_number(answer), float(truth[0])
    relative = (abs(value - wanted) / wanted if value is not None and wanted else None)
    return {"em": score_answer(answer, truth, "number")["em"], "rel_err": relative,
            "within10": None if relative is None else float(relative <= 0.10)}


def score_global(answer: str | None, q: dict, mode: Mode = MATCH_F1) -> dict:
    """Every score of one answer (the parsed ANSWER line, or None when it is missing)."""
    kind, truth = q["kind"], q["answer"]
    vocab = VOCABS[q["vocab"]] if q.get("vocab") else ()
    abstained = answer is not None and ABSTAIN.lower() in answer.lower()
    out = dict(EMPTY) | {"abstained": float(abstained)}
    if answer is None or abstained:
        return out | {"em": 0.0, "primary": 0.0}
    if kind == "number":
        out |= _number(answer, truth)
    elif kind in ("list", "theme"):
        out |= vocab_f1(answer, truth, vocab, mode)
    elif kind == "ranking":
        out |= tau_b(answer, q["counts"], vocab, mode)
    elif vocab:  # an entity or a text that names a vocabulary entry (GC10, GC11)
        mapped = vocab_f1(answer, truth, vocab, mode)
        out |= {"em": mapped["em"], "matched": mapped["matched"],
                "unmatched": mapped["unmatched"]}
    else:  # a note title (GD02, GD06)
        scored = score_answer(answer, truth, "entity")
        out |= {"em": scored["em"], "f1": scored["f1"]}
    return out | {"primary": primary(out, kind)}


def sweep(answer: str | None, q: dict) -> dict[str, float]:
    """`primary` under every matcher mode, keyed by the mode as text."""
    return {str(mode): score_global(answer, q, mode)["primary"] for mode in MATCH_SWEEP}

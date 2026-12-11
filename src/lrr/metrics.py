"""Retrieval and answer metrics. All of them are deterministic.

Evidence is a list of groups: every group is needed, and any document in a
group satisfies it. Metrics are computed over ranked documents, not chunks.
"""

from __future__ import annotations

import math
import re
import string
import unicodedata
from collections import Counter
from collections.abc import Callable
from datetime import date

Evidence = list[list[str]]


def dedupe(ranked: list[str]) -> list[str]:
    return list(dict.fromkeys(ranked))


def recall_at_k(ranked: list[str], evidence: Evidence, k: int) -> float:
    """Share of evidence groups with at least one document in the top k."""
    top = set(dedupe(ranked)[:k])
    return sum(1 for g in evidence if top.intersection(g)) / len(evidence)


def complete_at_k(ranked: list[str], evidence: Evidence, k: int) -> float:
    """1 if every evidence group is covered in the top k, else 0."""
    return float(recall_at_k(ranked, evidence, k) == 1.0)


def mrr(ranked: list[str], evidence: Evidence) -> float:
    """Reciprocal rank of the first document that belongs to any evidence group."""
    relevant = {d for g in evidence for d in g}
    for rank, doc in enumerate(dedupe(ranked), start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], evidence: Evidence, k: int) -> float:
    """Binary-gain nDCG where each evidence group can be credited only once."""
    open_groups = [set(g) for g in evidence]
    dcg = 0.0
    for rank, doc in enumerate(dedupe(ranked)[:k], start=1):
        hit = next((g for g in open_groups if doc in g), None)
        if hit is not None:
            open_groups.remove(hit)
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(k, len(evidence)) + 1))
    return dcg / ideal


ARTICLES = re.compile(r"\b(a|an|the)\b")
MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december"
    .split(), start=1)}
ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
LONG = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(MONTHS) + r"),? (\d{4})\b")
US = re.compile(r"\b(" + "|".join(MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})\b")
# Characters that may stand between digit groups of one number: plain, no-break,
# thin and narrow no-break spaces.
GROUP_SPACES = " \u00a0\u2009\u202f"
NUMBER = re.compile(
    r"(?:(?<![^\W_])-)?"  # a hyphen is a minus sign only after neither a letter nor a digit
    r"(?<![^\W_])"  # the number does not touch a letter or digit on its left (Q3, v2)
    r"(?<![^\W\d_]-)"  # nor follow a letter-run and a hyphen (INC-1029)
    r"(?<!\d[.,])"  # nor start inside another number
    r"(?:\d{1,3}(?:[" + GROUP_SPACES + r"]\d{3})+(?!\d)|\d[\d,]*)"
    r"(?:\.\d+)?"
)


def normalise(text: str) -> str:
    text = text.lower().replace("[[", "").replace("]]", "")
    text = "".join(ch if ch not in string.punctuation else " " for ch in text)
    return " ".join(ARTICLES.sub(" ", text).split())


def find_date(text: str) -> str | None:
    low = text.lower()
    if m := ISO.search(low):
        return m.group(0)
    if m := LONG.search(low):
        return date(int(m.group(3)), MONTHS[m.group(2)], int(m.group(1))).isoformat()
    if m := US.search(low):
        return date(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2))).isoformat()
    return None


def find_number(text: str) -> float | None:
    """The first number in `text` that is not part of a record id or label.

    A candidate is an optional minus sign, digits, and an optional decimal part.
    A number that touches a letter or digit on its left ("Q3", "v2") is not a
    candidate, nor is one that follows a letter-run and a hyphen ("INC-1029"),
    nor one that starts inside another number. A hyphen is a minus sign only when
    no letter or digit precedes it. Commas between digits are thousands
    separators. A space (plain, no-break, thin or narrow no-break) is a thousands
    separator only between groups of exactly three digits after a head of one to
    three digits ("1 234 567"); any other space ends the number, so "Q3 2024"
    gives 2024, not 32024. The first remaining candidate is the answer.
    """
    m = NUMBER.search(text)
    if m is None:
        return None
    return float(re.sub("[," + GROUP_SPACES + "]", "", m.group(0)))


# A comma between digits with exactly three digits after it: "11,900" -> "11900".
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
PUNCTUATION = set(string.punctuation)


# U+2010 to U+2015 (hyphens and dashes) and U+2212 (minus sign) read as "-".
DASHES = str.maketrans({ch: "-" for ch in [*map(chr, range(0x2010, 0x2016)), "\u2212"]})


def fold_text(text: str) -> str:
    """Accents dropped (NFKD, then combining marks removed) and Unicode dashes made
    plain hyphens, so that typography alone cannot decide a match."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return plain.translate(DASHES)


def squad_normalise(text: str) -> str:
    """The SQuAD v1.1 answer normalisation, used for the public set's span answers:
    lower case, punctuation removed (not turned into spaces, so "11,900" stays one
    number), articles dropped, whitespace collapsed. Thousands separators go first
    so that the rule reads as intended, though removing the comma does the same.

    One departure from SQuAD: accents and Unicode dashes are folded first, on both
    sides (fold_text). Without it, a correct answer typed without the accent
    ("Michael Buble") or with a plain hyphen ("323-272 BC" for "323\u2013272 BC")
    was scored wrong on four MuSiQue questions, and the arm that cannot see the
    passages, and so cannot copy their typography, stood to lose most."""
    text = THOUSANDS.sub("", fold_text(text).lower())
    text = "".join(ch for ch in text if ch not in PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, gold: str, norm: Callable[[str], str] = normalise) -> float:
    p, g = norm(prediction).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def split_list(prediction: str) -> list[str]:
    parts = re.split(r";|\n|,| and ", prediction)
    return [normalise(p) for p in parts if normalise(p)]


ABSTAIN = "NOT_FOUND"


def score_answer(prediction: str, gold: list[str], kind: str) -> dict[str, float]:
    """Exact match and F1 for one answer. `prediction` is the model's ANSWER line."""
    abstained = ABSTAIN.lower() in prediction.lower()
    if kind == "none":
        return {"em": float(abstained), "f1": float(abstained), "abstained": float(abstained)}
    if abstained:
        return {"em": 0.0, "f1": 0.0, "abstained": 1.0}
    if kind == "date":
        em = float(find_date(prediction) == gold[0])
        return {"em": em, "f1": em, "abstained": 0.0}
    if kind == "number":
        value = find_number(prediction)
        em = float(value is not None and abs(value - float(gold[0])) < 1e-6)
        return {"em": em, "f1": em, "abstained": 0.0}
    if kind == "list":
        predicted, wanted = set(split_list(prediction)), {normalise(g) for g in gold}
        hit = len(predicted & wanted)
        f1 = 0.0 if hit == 0 else 2 * hit / (len(predicted) + len(wanted))
        return {"em": float(predicted == wanted), "f1": f1, "abstained": 0.0}
    if kind == "aliases":
        return span_scores(prediction, gold)
    em = float(normalise(prediction) == normalise(gold[0]))
    return {"em": em, "f1": token_f1(prediction, gold[0]), "abstained": 0.0}


def span_scores(prediction: str, aliases: list[str]) -> dict[str, float]:
    """SQuAD-style exact match and token F1 against the best of the public set's
    aliases, which are spans as the source passage writes them. Dates are not
    converted: "1942-02-15" does not match "15 February 1942". The public prompt
    is what prevents that case, by asking for the answer as the passages write it
    (lrr.prompts)."""
    answer = squad_normalise(prediction)
    em = float(any(answer == squad_normalise(g) for g in aliases))
    f1 = max(token_f1(prediction, g, squad_normalise) for g in aliases)
    return {"em": em, "f1": f1, "abstained": 0.0}

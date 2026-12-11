"""A fixed, balanced order of the questions, and the `--limit` sample taken from it.

The question files are sorted by type, so the first N rows of a file are all one
kind of question (factoid on the vault, 2-hop on MuSiQue). A pilot run on such a
prefix says nothing about the types where agent loops run long and answers are
hard to parse, and a run stopped at its spend cap would lose the last types of
the file. `balanced` takes turns over the types; within a type over its
families; within a family over its subtypes; each shuffled with a fixed seed.
Every prefix of that order is a balanced slice, so the runs start questions in
it, and `stratified` takes the first N of it as the `--limit` sample. The same N
questions come back on every run, and a larger N contains a smaller one, so a
pilot's rows are reused.

The family is the level the report breaks results out by. Without it a family
with many subtypes (link-following has eight alias paths, but four opaque ones)
would take most of a small sample.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence

SEED = 20261209
HOPS = re.compile(r"(\d+)hop")

Key = Callable[[dict], str]


def hops(subtype: str) -> int:
    """MuSiQue names the count ('3hop'); a vault path has one step per hop."""
    named = HOPS.fullmatch(subtype)
    return int(named.group(1)) if named else len(subtype.split("/"))


def family(question: dict) -> str:
    """Link-following: the kind of link (backlink, opaque, alias); multi-hop: the
    hop count; any other type: its subtype."""
    subtype = str(question["subtype"])
    if question["type"] == "link-following":
        return subtype.split("/")[0]
    if question["type"] == "multi-hop":
        return str(hops(subtype))
    return subtype


def _type(question: dict) -> str:
    return str(question["type"])


def _subtype(question: dict) -> str:
    return str(question["subtype"])


KEYS: tuple[Key, ...] = (_type, family, _subtype)


def _interleave(groups: list[list[dict]]) -> list[dict]:
    """One from each group in turn, until all are used up."""
    order: list[dict] = []
    for depth in range(max((len(g) for g in groups), default=0)):
        order.extend(g[depth] for g in groups if depth < len(g))
    return order


def _order(items: list[dict], keys: Sequence[Key], rng: random.Random) -> list[dict]:
    if not keys:
        return rng.sample(items, len(items))
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(keys[0](item), []).append(item)
    return _interleave([_order(groups[name], keys[1:], rng) for name in sorted(groups)])


def balanced(questions: list[dict], keys: Sequence[Key] = KEYS,
             seed: int = SEED) -> list[dict]:
    """Every question, in turns over `keys`; the same order on every call."""
    return _order(list(questions), keys, random.Random(seed))


def stratified(questions: list[dict], n: int, keys: Sequence[Key] = KEYS,
               seed: int = SEED) -> list[dict]:
    """The first N of the balanced order, in file order. N of 0 means all of them."""
    if not n or n >= len(questions):
        return list(questions)
    picked = {id(q) for q in balanced(questions, keys, seed)[:n]}
    return [q for q in questions if id(q) in picked]

"""Which notes a question may be written about, and in which seeded order.

A writer who picks its own notes picks easy ones. So the candidates of each type are
listed by fixed rules, sorted, permuted with one seeded generator, and taken in that
order; a candidate whose source note already serves a slot is skipped, and the skip
is logged. The filters remove link questions that would not need their link: a target
note that already names the start page, or whose title is a single content word that
any question about the plugin would contain.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np

from lrr.next.real_vault.notes import RealVault, blank_code, split_front
from lrr.next.real_vault.questions import content_terms, phrase_in
from lrr.next.real_vault.settings import (
    BACKLINK,
    BACKLINK_LINKERS,
    INDEX_PREFIX,
    MIN_PROSE_WORDS,
    PROSE_WORD,
    RELEASE_FOLDER,
    WRITERS,
)

COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
WORD = re.compile(PROSE_WORD)
Plan = tuple[tuple[str, str, int, str], ...]


@dataclass(frozen=True, order=True)
class Candidate:
    subtype: str
    notes: tuple[str, ...]  # (A,) or (A, B); (B,) for a backlink target
    linkers: tuple[str, ...] = ()  # the notes linking to B, for a backlink target


@dataclass(frozen=True)
class Pool:
    candidates: int  # before the draw-time filters
    removed: dict[str, int]  # filter name -> candidates it removed, in filter order
    pool: list[Candidate] = field(default_factory=list)


def prose_words(text: str) -> int:
    """Words of prose in the body: code blanked, HTML comments removed."""
    _, body = split_front(text)
    return len(WORD.findall(COMMENT.sub(" ", blank_code(body))))


def drawable(rv: RealVault) -> list[str]:
    """Notes with enough prose that are neither section indexes nor release notes."""
    return sorted(note for note, raw in rv.raw.items()
                  if prose_words(raw) >= MIN_PROSE_WORDS
                  and not note.startswith(INDEX_PREFIX)
                  and not rv.vault.notes[note].path.startswith(f"{RELEASE_FOLDER}/"))


def _filtered(subtype: str, found: list[Candidate],
              filters: list[tuple[str, object]]) -> Pool:
    removed: dict[str, int] = {}
    kept = sorted(found)
    for name, drop in filters:
        before = len(kept)
        kept = [c for c in kept if not drop(c)]  # type: ignore[operator]
        removed[name] = before - len(kept)
    return Pool(len(found), removed, kept)


def _folder(rv: RealVault, note: str) -> str:
    return rv.vault.notes[note].path.rpartition("/")[0]


def candidates(rv: RealVault) -> dict[str, Pool]:
    """The candidates of every type after the draw-time filters, with how many each
    filter removed."""
    notes = drawable(rv)
    inside = set(notes)
    vault, raw = rv.vault, rv.raw
    links = {n: set(vault.notes[n].links) for n in vault.notes}
    hops = [Candidate("link/hop", (a, b)) for a in notes for b in vault.notes[a].links
            if b in inside]
    targets = [Candidate(BACKLINK, (b,), tuple(sorted(vault.backlinks.get(b, []))))
               for b in notes
               if BACKLINK_LINKERS[0] <= len(vault.backlinks.get(b, [])) <= BACKLINK_LINKERS[1]]
    pairs = [Candidate("folder/two_notes", (a, b)) for i, a in enumerate(notes)
             for b in notes[i + 1:]
             if _folder(rv, a) == _folder(rv, b) and b not in links[a] and a not in links[b]]
    return {
        "note/fact": Pool(len(notes), {}, [Candidate("note/fact", (n,)) for n in notes]),
        "link/hop": _filtered("link/hop", hops, [
            ("b_names_a", lambda c: phrase_in([raw[c.notes[1]]], c.notes[0])),
            ("b_title_one_term", lambda c: len(content_terms(c.notes[1])) < 2)]),
        BACKLINK: _filtered(BACKLINK, targets, [
            ("b_links_linker", lambda c: bool(links[c.notes[0]] & set(c.linkers))),
            ("b_names_linker", lambda c: any(phrase_in([raw[c.notes[0]]], linker)
                                             for linker in c.linkers))]),
        "folder/two_notes": Pool(len(pairs), {}, sorted(pairs)),
    }


def sources(subtype: str, notes: list[str]) -> list[str]:
    """The notes a slot uses up: both notes of a pair, only the target of a backlink
    question (its linkers come from the graph)."""
    return notes[:1] if subtype == BACKLINK else list(notes)


def used_notes(state: dict) -> list[str]:
    """The source notes of every slot not discarded. A discarded slot gives its notes
    back: the design skips a candidate whose note is a source of an accepted slot, and
    with only 4 spare link and 2 spare backlink candidates after the first draw,
    holding the notes of failed slots would leave those types short."""
    gone = set(state["discarded"])
    return sorted({note for slot in state["slots"] if slot["slot"] not in gone
                   for note in sources(slot["subtype"], slot["notes"])})


def next_candidate(state: dict, subtype: str, replaces: int | None = None
                   ) -> tuple[dict, dict | None]:
    """The next candidate of a type whose source notes are all unused, as a new slot,
    and the new state; None when the type's candidates have run out."""
    state = copy.deepcopy(state)
    order = state["orders"][subtype]
    used = set(used_notes(state))
    skipped = 0
    while state["next"][subtype] < len(order):
        position = state["next"][subtype]
        state["next"][subtype] += 1
        candidate = order[position]
        if used & set(sources(subtype, candidate["notes"])):
            state["skips"].append({"subtype": subtype, "candidate": position,
                                   "notes": candidate["notes"], "reason": "source used"})
            skipped += 1
            continue
        number = len(state["slots"])
        plan = state["plan"][subtype]
        slot = {"slot": number, "type": plan["type"], "subtype": subtype,
                "family": plan["family"], "notes": candidate["notes"],
                "linkers": candidate["linkers"], "candidate": position,
                "skipped_before": skipped, "writer": number % WRITERS, "replaces": replaces}
        state["slots"].append(slot)
        return state, slot
    return state, None


def draw(pools: dict[str, Pool], plan: Plan, seed: int) -> dict:
    """Permute each type's sorted candidates with one generator, in plan order, and
    fill the planned slots. The state is plain JSON, so the protocol can keep it."""
    rng = np.random.default_rng(seed)
    orders = {}
    for _, subtype, _, _ in plan:
        ordered = sorted(pools[subtype].pool)
        orders[subtype] = [{"notes": list(ordered[int(i)].notes),
                            "linkers": list(ordered[int(i)].linkers)}
                           for i in rng.permutation(len(ordered))]
    state: dict = {"seed": seed, "orders": orders, "next": dict.fromkeys(orders, 0),
                   "discarded": [], "slots": [], "skips": [], "shortfall": {},
                   "plan": {subtype: {"type": type_, "n": n, "family": family}
                            for type_, subtype, n, family in plan}}
    for _, subtype, n, _ in plan:
        for filled in range(n):
            state, slot = next_candidate(state, subtype)
            if slot is None:
                state["shortfall"][subtype] = n - filled
                break
    return state

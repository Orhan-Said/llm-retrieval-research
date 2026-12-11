"""Cross-note questions: lists, counts, comparisons and sums over several notes."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator

from lrr.vault.chains import Question
from lrr.vault.notes import Registry
from lrr.vault.world import Division

Draft = tuple[str, str, list[str], str, str, list[list[str]], bool]


def _notes(registry: Registry, subject: str, pred: str) -> list[str]:
    return list(registry.get(subject, pred).notes)


def projects_of_team(div: Division, reg: Registry) -> Iterator[Draft]:
    for t in div.teams:
        mine = [p for p in div.projects if p.team == t.key]
        yield ("projects_of_team", f"Which projects is {t.key} responsible for?",
               [p.key for p in mine], "list",
               f"{t.key} is responsible for {' and '.join(p.key for p in mine)}.",
               [_notes(reg, p.key, "team") for p in mine], True)


def incidents_on_component(div: Division, reg: Registry) -> Iterator[Draft]:
    for c in div.components:
        hits = [i for i in div.incidents if i.component == c.key]
        if len(hits) >= 2:
            yield ("incidents_on_component", f"Which incidents affected {c.key}?",
                   [i.key for i in hits], "list",
                   f"{' and '.join(i.key for i in hits)} affected {c.key}.",
                   [_notes(reg, i.key, "component") for i in hits], True)


def incident_count_for_team(div: Division, reg: Registry) -> Iterator[Draft]:
    for t in div.teams:
        owned = [c.key for c in div.components if c.owner_team == t.key]
        hits = [i for i in div.incidents if i.component in owned]
        if hits:
            yield ("incident_count_for_team",
                   f"How many incidents affected components owned by {t.key}?",
                   [str(len(hits))], "number",
                   f"{len(hits)} incidents affected components owned by {t.key}: "
                   f"{', '.join(i.key for i in hits)}.",
                   [_notes(reg, c, "owner_team") for c in owned]
                   + [_notes(reg, i.key, "component") for i in hits], True)


def members_at_office(div: Division, reg: Registry) -> Iterator[Draft]:
    people = {p.key: p for p in div.people}
    for t in div.teams:
        for o in div.offices:
            here = [m for m in t.members if people[m].office == o.key]
            if here and len(here) < len(t.members):
                yield ("members_at_office",
                       f"How many members of {t.key} are based at the {o.key}?",
                       [str(len(here))], "number",
                       f"Members of {t.key} based at the {o.key}: {', '.join(here)}. "
                       f"That makes {len(here)}.",
                       [_notes(reg, m, "office") for m in t.members], False)


def earlier_project(div: Division, reg: Registry, rng: random.Random) -> Iterator[Draft]:
    pairs = [(a, b) for a in div.projects for b in div.projects if a.key < b.key]
    for a, b in rng.sample(pairs, 3):
        first = a if a.start < b.start else b
        yield ("earlier_project", f"Which project started earlier, {a.key} or {b.key}?",
               [first.key], "entity",
               f"{a.key} started on {a.start.isoformat()} and {b.key} started on "
               f"{b.start.isoformat()}, so {first.key} started earlier.",
               [_notes(reg, a.key, "start"), _notes(reg, b.key, "start")], True)


def joined_first(div: Division, reg: Registry, rng: random.Random) -> Iterator[Draft]:
    for _ in range(3):
        trio = rng.sample(div.people, 3)
        first = min(trio, key=lambda p: p.joined)
        names = [p.key for p in trio]
        yield ("joined_first", f"Who joined first: {names[0]}, {names[1]} or {names[2]}?",
               [first.key], "entity",
               "; ".join(f"{p.key} joined on {p.joined.isoformat()}" for p in trio)
               + f". {first.key} joined first.",
               [_notes(reg, p.key, "joined") for p in trio], True)


def combined_funding(div: Division, reg: Registry) -> Iterator[Draft]:
    for t in div.teams:
        mine = [p for p in div.projects if p.team == t.key]
        total = sum(p.budget for p in mine)
        yield ("combined_funding",
               f"What is the combined approved funding, in euros, of the projects run by {t.key}?",
               [str(total)], "number",
               " ".join(f"{p.key} has approved funding of {p.budget} euros." for p in mine)
               + f" The combined funding is {total} euros.",
               [_notes(reg, p.key, "budget") for p in mine], False)


def attended_both(div: Division, reg: Registry, rng: random.Random) -> Iterator[Draft]:
    pairs = [(a, b) for a in div.meetings for b in div.meetings if a.key < b.key]
    rng.shuffle(pairs)
    for a, b in pairs:
        both = [x for x in a.attendees if x in b.attendees]
        if both:
            yield ("attended_both",
                   f"Who attended both the {a.key} meeting and the {b.key} meeting?",
                   both, "list", f"{' and '.join(both)} attended both meetings.",
                   [_notes(reg, a.key, "attendees"), _notes(reg, b.key, "attendees")], False)


def longest_incident_for_team(div: Division, reg: Registry) -> Iterator[Draft]:
    for t in div.teams:
        owned = [c.key for c in div.components if c.owner_team == t.key]
        hits = [i for i in div.incidents if i.component in owned]
        if len(hits) >= 2:
            worst = max(hits, key=lambda i: i.duration)
            yield ("longest_incident_for_team",
                   f"Which incident on a component owned by {t.key} lasted the longest?",
                   [worst.key], "entity",
                   "; ".join(f"{i.key} lasted {i.duration} minutes" for i in hits)
                   + f". {worst.key} lasted the longest.",
                   [_notes(reg, c, "owner_team") for c in owned]
                   + [_notes(reg, i.key, "duration") for i in hits], False)


def latest_decision(div: Division, reg: Registry) -> Iterator[Draft]:
    for pr in div.projects:
        mine = [d for d in div.decisions if d.project == pr.key]
        if len(mine) >= 2:
            last = max(mine, key=lambda d: d.date)
            yield ("latest_decision",
                   f"Which is the most recent decision record for {pr.key}?",
                   [last.key], "entity",
                   "; ".join(f"{d.key} is dated {d.date.isoformat()}" for d in mine)
                   + f". {last.key} is the most recent.",
                   [_notes(reg, d.key, "date") for d in mine], True)


BUILDERS: list[tuple[Callable, bool]] = [
    (projects_of_team, False), (incidents_on_component, False),
    (incident_count_for_team, False), (members_at_office, False), (earlier_project, True),
    (joined_first, True), (combined_funding, False), (attended_both, True),
    (longest_incident_for_team, False), (latest_decision, False),
]


def build_crossnote(world: list[Division], registry: Registry, rng: random.Random,
                    per_builder: int) -> list[Question]:
    out: list[Question] = []
    for builder, needs_rng in BUILDERS:
        drafts: list[tuple[int, Draft]] = []
        for div in world:
            made = builder(div, registry, rng) if needs_rng else builder(div, registry)
            drafts += [(div.index, d) for d in made]
        rng.shuffle(drafts)
        if len(drafts) < per_builder:
            raise RuntimeError(f"{builder.__name__}: {len(drafts)} candidates")
        for division, (subtype, text, answer, kind, reference, evidence, sql) in (
                drafts[:per_builder]):
            out.append(Question(f"X{len(out) + 1:03d}", "cross-note", subtype, text, answer, kind,
                                reference, evidence, division, sql))
    return out

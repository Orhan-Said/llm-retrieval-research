"""Link-following questions: the answer is reached through a link between notes.

Three kinds:
- backlink: the answer is the set of notes that link TO a note; the note itself
  does not list them. The question names that note, and every answering note
  links to it by name, so a keyword search for the name finds them too.
- opaque: a note links to a target by id, and the target never names that note.
- alias: a journal entry links to a target under a nickname, and the question
  uses the nickname. Nicknames come from one shared pool, so they recur across
  divisions; the question also gives the entry's author and date, which pick
  out one journal entry. The target note never contains the nickname.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

from lrr.vault.chains import PREDICATES, Question
from lrr.vault.notes import Registry
from lrr.vault.world import Division

Draft = tuple[str, str, list[str], str, str, list[list[str]]]


def _notes(registry: Registry, subject: str, pred: str) -> list[str]:
    return list(registry.get(subject, pred).notes)


def backlinks(div: Division, reg: Registry) -> Iterator[Draft]:
    for d in div.decisions:
        cited = [m.key for m in div.meetings if d.key in m.decisions]
        if cited:
            yield ("backlink/meetings_citing_decision", f"Which meetings revisited {d.key}?",
                   cited, "list", f"{d.key} was revisited at: {', '.join(cited)}.",
                   [_notes(reg, m, "decisions") for m in cited])
        newer = [x.key for x in div.decisions if x.supersedes == d.key]
        if newer:
            yield ("backlink/superseded_by", f"Which decision record replaced {d.key}?",
                   newer, "entity", f"{newer[0]} replaced {d.key}.",
                   [_notes(reg, newer[0], "supersedes")])
    for p in div.people:
        mentees = [q.key for q in div.people if q.mentor == p.key]
        if mentees:
            yield ("backlink/mentees", f"Who is mentored by {p.key}?", mentees, "list",
                   f"{p.key} mentors {', '.join(mentees)}.",
                   [_notes(reg, m, "mentor") for m in mentees])
    for c in div.components:
        users = [pr.key for pr in div.projects if c.key in pr.components]
        if users:
            yield ("backlink/projects_touching_component", f"Which projects touch {c.key}?",
                   users, "list", f"{c.key} is touched by {', '.join(users)}.",
                   [_notes(reg, u, "components") for u in users])
        callers = [x.key for x in div.components if c.key in x.depends_on]
        if callers:
            yield ("backlink/callers", f"Which components call {c.key} at runtime?",
                   callers, "list", f"{c.key} is called by {', '.join(callers)}.",
                   [_notes(reg, x, "depends_on") for x in callers])
    for v in div.vendors:
        users = [c.key for c in div.components if c.vendor == v.key]
        yield ("backlink/components_on_vendor", f"Which component relies on {v.key}?",
               users, "entity", f"{users[0]} relies on {v.key}.",
               [_notes(reg, users[0], "vendor")])
    for m in div.meetings:
        logs = [g.key for g in div.logs if g.meeting == m.key]
        yield ("backlink/journal_mentions", f"Which journal entry mentions the {m.key} meeting?",
               logs, "entity", f"{logs[0]} mentions the {m.key} meeting.",
               [_notes(reg, logs[0], "meeting")])


ASKS = {
    "incident": ("root_cause", "duration", "resolved_by", "detected_by"),
    "decision": ("chosen", "decided_by", "rejected"),
    "meeting": ("facilitator",),
}
NOUN = {"incident": "incident", "decision": "decision record", "meeting": "meeting"}


def _ask(kind: str, pred: str, x: str) -> str:
    return PREDICATES[(kind, pred)].question.format(x=x).replace("the the ", "the ")


def opaque(div: Division, reg: Registry, rng: random.Random) -> Iterator[Draft]:
    incidents = {i.key: i for i in div.incidents}
    for pr in div.projects:
        if not reg.has(pr.key, "incidents"):
            continue
        linked = [incidents[k] for k in reg.get(pr.key, "incidents").value]
        for sev in (1, 2, 3):
            match = [i for i in linked if i.severity == sev]
            if len(match) != 1:
                continue
            pred = rng.choice(ASKS["incident"])
            target = match[0]
            x = f"the SEV{sev} incident listed under the related incidents of {pr.key}"
            value = reg.get(target.key, pred).value
            yield (f"opaque/{pred}", _ask("incident", pred, x), [str(value)],
                   "number" if pred == "duration" else
                   "entity" if pred == "resolved_by" else "text",
                   f"The SEV{sev} incident listed under {pr.key} is {target.key}. "
                   + PREDICATES[("incident", pred)].statement.format(x=target.key, v=value),
                   [_notes(reg, pr.key, "incidents"), _notes(reg, target.key, pred)])


def alias(div: Division, reg: Registry, kinds: dict[str, str],
          rng: random.Random) -> Iterator[Draft]:
    for g in div.logs:
        if not g.alias or not g.alias_target:
            continue
        kind = kinds[g.alias_target]
        pred = rng.choice(ASKS[kind])
        spec = PREDICATES[(kind, pred)]
        x = (f"the {NOUN[kind]} that the journal entry of {g.author} for "
             f"{g.date.isoformat()} calls \"{g.alias}\"")
        question = spec.question.format(x=x)
        question = question.replace("the the ", "the ").replace(" meeting meeting", " meeting")
        if kind == "meeting":
            question = f"Who facilitated {x}?"
        value = reg.get(g.alias_target, pred).value
        answer_kind = spec.out if spec.out in {"number", "text", "date"} else "entity"
        yield (f"alias/{kind}.{pred}", question, [str(value)], answer_kind,
               f"In the journal entry {g.key}, \"{g.alias}\" links to {g.alias_target}. "
               + spec.statement.format(x=g.alias_target, v=value),
               [_notes(reg, g.key, "alias"), _notes(reg, g.alias_target, pred)])


def build_link_questions(world: list[Division], registry: Registry, kinds: dict[str, str],
                         rng: random.Random, counts: dict[str, int]) -> list[Question]:
    pools: dict[str, list[tuple[int, Draft]]] = {"backlink": [], "opaque": [], "alias": []}
    for div in world:
        pools["backlink"] += [(div.index, d) for d in backlinks(div, registry)]
        pools["opaque"] += [(div.index, d) for d in opaque(div, registry, rng)]
        pools["alias"] += [(div.index, d) for d in alias(div, registry, kinds, rng)]
    out: list[Question] = []
    for family, pool in pools.items():
        rng.shuffle(pool)
        picked: list[tuple[int, Draft]] = []
        per_subtype: dict[str, int] = {}
        cap = 2 if family == "backlink" else 99
        for division, draft in pool:
            if per_subtype.get(draft[0], 0) < cap and len(picked) < counts[family]:
                per_subtype[draft[0]] = per_subtype.get(draft[0], 0) + 1
                picked.append((division, draft))
        if len(picked) < counts[family]:
            raise RuntimeError(f"{family}: only {len(picked)} of {counts[family]} candidates")
        for division, (subtype, text, answer, kind, reference, evidence) in picked:
            out.append(Question(f"L{len(out) + 1:03d}", "link-following", subtype, text, answer,
                                kind, reference, evidence, division))
    return out

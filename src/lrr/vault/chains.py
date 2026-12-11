"""Single-hop and multi-hop questions, built by walking facts in the registry.

Each predicate has a noun phrase (used when it is an inner hop), a question
(used when it is the last hop) and a statement (used for the reference answer).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from lrr.vault.names import FIRST, LAST
from lrr.vault.notes import Registry


@dataclass
class Question:
    id: str
    type: str
    subtype: str
    question: str
    answer: list[str]
    answer_kind: str  # entity | date | number | text | list | none
    reference: str
    evidence: list[list[str]]  # every group is needed; any note in a group will do
    division: int
    sql_friendly: bool = False
    path: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Pred:
    out: str  # kind of the value: an entity kind, or date/number/text
    question: str
    statement: str
    phrase: str = ""


P = Pred
PREDICATES: dict[tuple[str, str], Pred] = {
    ("person", "office"): P("office", "Which office is {x} based at?", "{x} is based at the {v}.",
                            "the office where {x} is based"),
    ("person", "team"): P("team", "Which team does {x} belong to?", "{x} is on {v}.",
                          "the team that {x} belongs to"),
    ("person", "mentor"): P("person", "Who mentors {x}?", "{x} is mentored by {v}.",
                            "the mentor of {x}"),
    ("person", "joined"): P("date", "On what date did {x} join?", "{x} joined on {v}."),
    ("person", "role"): P("text", "What is the job title of {x}?", "{x} is a {v}."),
    ("project", "lead"): P("person", "Who leads {x}?", "{x} is led by {v}.", "the lead of {x}"),
    ("project", "sponsor"): P("person", "Who sponsors {x}?", "{x} is sponsored by {v}.",
                              "the sponsor of {x}"),
    ("project", "budget"): P("number", "How much funding, in euros, was approved for {x}?",
                             "{x} has approved funding of {v} euros."),
    ("project", "target"): P("date", "What is the target date of {x}?",
                             "{x} has a target date of {v}."),
    ("project", "start"): P("date", "On what date did work on {x} start?", "{x} started on {v}."),
    ("project", "depends_on"): P("project", "Which project is {x} blocked on?",
                                 "{x} is blocked on {v}.", "the project that {x} is blocked on"),
    ("project", "uptime"): P("number", "What uptime percentage did {x} record in Q3 2024?",
                             "{x} recorded {v}% uptime in Q3 2024."),
    ("project", "tickets_closed"): P("number", "How many tickets did {x} close in Q3 2024?",
                                     "{x} closed {v} tickets in Q3 2024."),
    ("component", "maintainer"): P("person", "Who is the primary maintainer of {x}?",
                                   "{x} is maintained by {v}.", "the primary maintainer of {x}"),
    ("component", "owner_team"): P("team", "Which team owns {x}?", "{x} is owned by {v}.",
                                   "the team that owns {x}"),
    ("component", "vendor"): P("vendor", "Which external supplier does {x} rely on?",
                               "{x} relies on {v}.", "the external supplier that {x} relies on"),
    ("component", "language"): P("text", "Which programming language is {x} written in?",
                                 "{x} is written in {v}."),
    ("component", "introduced"): P("number", "In which year did {x} first go live?",
                                   "{x} first went live in {v}."),
    ("incident", "component"): P("component", "Which component did {x} affect?",
                                 "{x} affected {v}.", "the component affected by {x}"),
    ("incident", "resolved_by"): P("person", "Who resolved {x}?", "{x} was resolved by {v}.",
                                   "the person who resolved {x}"),
    ("incident", "root_cause"): P("text", "What was the root cause of {x}?",
                                  "The root cause of {x} was {v}."),
    ("incident", "duration"): P("number", "How many minutes did {x} last?",
                                "{x} lasted {v} minutes."),
    ("incident", "detected_by"): P("text", "How was {x} first detected?",
                                   "{x} was first detected through {v}."),
    ("incident", "follow_up"): P("decision", "Which decision record followed up {x}?",
                                 "The follow-up decision to {x} is {v}.",
                                 "the follow-up decision to {x}"),
    ("decision", "project"): P("project", "Which project does {x} belong to?",
                               "{x} belongs to {v}.", "the project that {x} belongs to"),
    ("decision", "decided_by"): P("person", "Who signed off {x}?", "{x} was signed off by {v}.",
                                  "the person who signed off {x}"),
    ("decision", "chosen"): P("text", "Which option was chosen in {x}?", "{x} chose {v}."),
    ("decision", "rejected"): P("text", "Which alternative was rejected in {x}?",
                                "{x} rejected {v}."),
    ("decision", "rationale"): P("text", "What was the deciding argument in {x}?",
                                 "The deciding argument in {x} was that {v}."),
    ("decision", "date"): P("date", "On what date was {x} signed off?",
                            "{x} was signed off on {v}."),
    ("decision", "supersedes"): P("decision", "Which decision record did {x} replace?",
                                  "{x} replaced {v}.", "the decision record that {x} replaced"),
    ("decision", "follows_incident"): P("incident", "Which incident prompted {x}?",
                                        "{x} was prompted by {v}.",
                                        "the incident that prompted {x}"),
    ("meeting", "facilitator"): P("person", "Who facilitated the {x} meeting?",
                                  "The {x} meeting was facilitated by {v}.",
                                  "the facilitator of the {x} meeting"),
    ("meeting", "project"): P("project", "Which project was the {x} meeting about?",
                              "The {x} meeting was about {v}.",
                              "the project discussed at the {x} meeting"),
    ("vendor", "account_owner"): P("person", "Who is the account owner for {x}?",
                                   "The account owner for {x} is {v}.",
                                   "the account owner for {x}"),
    ("vendor", "renewal"): P("date", "On what date does the {x} contract come up for renewal?",
                             "The {x} contract renews on {v}."),
    ("vendor", "contract_value"): P("number",
                                    "What is the annual contract value, in euros, for {x}?",
                                    "The {x} contract is worth {v} euros a year."),
    ("team", "lead"): P("person", "Who leads {x}?", "{x} is led by {v}.", "the lead of {x}"),
    ("team", "office"): P("office", "Which office is the home base of {x}?",
                          "{x} is based at the {v}.", "the home office of {x}"),
    ("team", "escalation"): P("person", "Who is the on-call escalation contact for {x}?",
                              "The on-call escalation contact for {x} is {v}.",
                              "the on-call escalation contact for {x}"),
    ("team", "onboarding_buddy"): P("person", "Who is the onboarding buddy on {x}?",
                                    "The onboarding buddy on {x} is {v}.",
                                    "the onboarding buddy on {x}"),
    ("team", "oncall_day"): P("text", "On which weekday does the on-call rotation of {x} "
                              "hand over?", "The on-call rotation of {x} hands over on {v}."),
    ("team", "review_cadence"): P("text", "How often does {x} hold architecture reviews?",
                                  "{x} holds architecture reviews {v}."),
    ("team", "deploy_window"): P("text", "What is the regular deploy window of {x}?",
                                 "The regular deploy window of {x} is {v}."),
    ("office", "site_lead"): P("person", "Who is the site lead of the {x}?",
                               "The site lead of the {x} is {v}.", "the site lead of the {x}"),
    ("office", "opened"): P("number", "In which year did the {x} open?", "The {x} opened in {v}."),
}

# Two-step paths whose answer is already in the first note, so they are not real hops.
SHORTCUTS = {
    ("lead", "team"), ("maintainer", "team"), ("escalation", "team"), ("onboarding_buddy", "team"),
    ("site_lead", "office"),
}
TERMINAL = {"date", "number", "text"}
SQL_FIELDS = {
    ("person", "team"), ("person", "joined"), ("person", "role"), ("project", "lead"),
    ("project", "target"), ("project", "start"), ("component", "owner_team"),
    ("component", "language"), ("incident", "component"), ("decision", "project"),
    ("decision", "date"), ("meeting", "project"), ("vendor", "renewal"), ("team", "office"),
    ("office", "opened"),
}


def walk(registry: Registry, kinds: dict[str, str], start: str, hops: int,
         rng: random.Random) -> list[tuple[str, str, object]] | None:
    """A random path of `hops` facts from `start`; None if it dead-ends."""
    steps: list[tuple[str, str, object]] = []
    seen, current = {start}, start
    for depth in range(hops):
        options = [
            pred for (kind, pred), spec in PREDICATES.items()
            if kind == kinds[current] and registry.has(current, pred)
            and (depth == hops - 1 or spec.out not in TERMINAL)
            and not (steps and (steps[-1][1], pred) in SHORTCUTS)
        ]
        rng.shuffle(options)
        for pred in options:
            value = registry.get(current, pred).value
            if value not in seen:
                steps.append((current, pred, value))
                if isinstance(value, str) and value in kinds:
                    seen.add(value)
                    current = value
                break
        else:
            return None
    return steps


def phrase(kinds: dict[str, str], steps: list[tuple[str, str, object]]) -> tuple[str, str]:
    """The question text and the reference answer for a path."""
    x = steps[0][0]
    for subject, pred, _ in steps[:-1]:
        x = PREDICATES[(kinds[subject], pred)].phrase.format(x=x)
    last_subject, last_pred, _ = steps[-1]
    question = PREDICATES[(kinds[last_subject], last_pred)].question.format(x=x)
    question = question.replace("the the ", "the ")
    reference = " ".join(
        PREDICATES[(kinds[s], p)].statement.format(x=s, v=v) for s, p, v in steps
    )
    return question, reference


Steps = list[tuple[str, str, object]]

# Words that name kinds of entity rather than one entity, so many titles share them.
GENERIC_WORDS = frozenset({"Project", "Team", "Office", "Systems", "Division"})
PEOPLE_WORDS = frozenset(FIRST) | frozenset(LAST)


def distinctive_words(name: str) -> tuple[str, ...]:
    """The made-up words in an entity's name, such as 'Giapu' in '2024-03-24 Giapu sync'.

    The generator coins each of these words once and reuses it in the names of
    related entities (a project, its meetings, its decisions), so a keyword
    search for the word finds all of them. First and last names come from
    small shared pools and recur across unrelated people, so they do not count.
    """
    return tuple(word for word in re.findall(r"[A-Z][a-z]{4,}", name)
                 if word not in GENERIC_WORDS and word not in PEOPLE_WORDS)


def later_hop_names_start(registry: Registry, texts: dict[str, str], steps: Steps) -> bool:
    """True when a note behind any hop after the first names the start entity.

    The question names the start entity, so a later note that contains its full
    name, or one of its made-up words, is found by a keyword search on the
    question. The hop before it is then not needed and the question is not a
    real multi-hop.
    """
    start = steps[0][0]
    words = [re.compile(rf"\b{word}\b") for word in distinctive_words(start)]
    later = [texts[note] for s, p, _ in steps[1:] for note in registry.get(s, p).notes]
    return any(start in text or any(w.search(text) for w in words) for text in later)


def _draw_paths(registry: Registry, kinds: dict[str, str], hops: int, count: int,
                rng: random.Random, taken: list[Steps],
                accept: Callable[[Steps], bool]) -> list[Steps]:
    """Add paths to `taken` until there are `count`, at most two per predicate pattern."""
    entities = sorted(e for e in kinds if kinds[e] in {k for k, _ in PREDICATES})
    paths = list(taken)
    used_patterns = Counter(tuple((kinds[s], p) for s, p, _ in path) for path in paths)
    used_facts = {(path[-1][0], path[-1][1]) for path in paths}
    attempts = 0
    while len(paths) < count and attempts < 200_000:
        attempts += 1
        start = rng.choice(entities)
        steps = walk(registry, kinds, start, hops, rng)
        if not steps:
            continue
        pattern = tuple((kinds[s], p) for s, p, _ in steps)
        last = (steps[-1][0], steps[-1][1])
        if used_patterns[pattern] >= 2 or last in used_facts and hops == 1:
            continue
        if any((steps[0][0], steps[0][1]) == (path[0][0], path[0][1]) for path in paths):
            continue
        groups = [set(registry.get(s, p).notes) for s, p, _ in steps]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
            continue  # one note would answer two hops, so it is not a real multi-hop
        if not accept(steps):
            continue
        used_patterns[pattern] += 1
        used_facts.add(last)
        paths.append(steps)
    if len(paths) < count:
        raise RuntimeError(f"only {len(paths)} of {count} {hops}-hop paths could be built")
    return paths


def _question(registry: Registry, kinds: dict[str, str], division_of: dict[str, int],
              steps: Steps, qid: str, type_: str) -> Question:
    pattern = tuple((kinds[s], p) for s, p, _ in steps)
    question, reference = phrase(kinds, steps)
    spec = PREDICATES[pattern[-1]]
    return Question(
        id=qid, type=type_, subtype="/".join(p for _, p, _ in steps), question=question,
        answer=[str(steps[-1][2])], answer_kind=spec.out if spec.out in TERMINAL else "entity",
        reference=reference, evidence=[list(registry.get(s, p).notes) for s, p, _ in steps],
        division=division_of[steps[0][0]],
        sql_friendly=all(pat in SQL_FIELDS for pat in pattern),
        path=[steps[0][0], steps[0][1], *[str(v) for _, _, v in steps]],
    )


def build_chain_questions(registry: Registry, texts: dict[str, str], kinds: dict[str, str],
                          division_of: dict[str, int], hops: int, count: int,
                          rng: random.Random, refill_rng: random.Random, prefix: str,
                          type_: str) -> list[Question]:
    """`count` questions of `hops` hops, none whose later hops name the start entity.

    Paths are drawn from the shared stream `rng` without the start-entity check,
    exactly as before it existed, so every family built after this one from the
    same stream keeps its questions. A path that fails the check gives up its
    slot, and its id, to a path drawn from `refill_rng`.
    """
    drawn = _draw_paths(registry, kinds, hops, count, rng, [], lambda _: True)

    def clean(steps: Steps) -> bool:
        return not later_hop_names_start(registry, texts, steps)

    kept = [steps for steps in drawn if clean(steps)]
    refills = iter(_draw_paths(registry, kinds, hops, count, refill_rng, kept, clean)[len(kept):])
    paths = [steps if clean(steps) else next(refills) for steps in drawn]
    return [_question(registry, kinds, division_of, steps, f"{prefix}{i:03d}", type_)
            for i, steps in enumerate(paths, start=1)]

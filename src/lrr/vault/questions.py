"""Build the question set for the vault: `python -m lrr.vault.questions`.

Questions are generated from the small vault's world, so their ground truth is
exact, and they stay valid in the larger vaults because divisions are closed.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from lrr.vault.build import ROOT, SEED, make
from lrr.vault.chains import Question, build_chain_questions
from lrr.vault.crossnote import build_crossnote
from lrr.vault.linkq import build_link_questions
from lrr.vault.names import Namer
from lrr.vault.notes import Registry
from lrr.vault.world import Division

COUNTS = {"factoid": 40, "multi-hop-2": 24, "multi-hop-3": 16, "cross-note-per-builder": 4,
          "backlink": 14, "opaque": 13, "alias": 13, "unanswerable-per-kind": 5}


def entity_kinds(world: list[Division]) -> tuple[dict[str, str], dict[str, int]]:
    kinds: dict[str, str] = {}
    division_of: dict[str, int] = {}
    for div in world:
        groups = {"office": div.offices, "team": div.teams, "person": div.people,
                  "project": div.projects, "component": div.components,
                  "incident": div.incidents, "decision": div.decisions,
                  "meeting": div.meetings, "vendor": div.vendors, "log": div.logs}
        for kind, items in groups.items():
            for item in items:
                kinds[item.key] = kind
                division_of[item.key] = div.index
    return kinds, division_of


def supplier_reachable(div: Division, key: str) -> bool:
    """Whether the component, or any component it calls directly or through others, has a
    supplier. Then a reader who follows the calls can name one, and the vault does not
    plainly lack the answer, so the question cannot count as unanswerable."""
    components = {c.key: c for c in div.components}
    stack, seen = [key], set()
    while stack:
        component = components[stack.pop()]
        if component.key in seen:
            continue
        seen.add(component.key)
        if component.vendor:
            return True
        stack.extend(component.depends_on)
    return False


def build_unanswerable(world: list[Division], registry: Registry, rng: random.Random,
                       per_kind: int, taken_titles: set[str]) -> list[Question]:
    """Questions the vault cannot answer: a missing fact or an entity that does not exist."""
    drafts: dict[str, list[tuple[int, str]]] = {"no_mentor": [], "no_vendor": [],
                                                "no_follow_up": [], "no_such_entity": []}
    for div in world:
        drafts["no_mentor"] += [(div.index, f"Who mentors {p.key}?")
                                for p in div.people if not p.mentor]
        drafts["no_vendor"] += [(div.index, f"Which external supplier does {c.key} rely on?")
                                for c in div.components if not supplier_reachable(div, c.key)]
        drafts["no_follow_up"] += [(div.index, f"Which decision record followed up {i.key}?")
                                   for i in div.incidents if not i.follow_up]
    namer = Namer(random.Random(f"{SEED}:ghosts"))
    while len(drafts["no_such_entity"]) < per_kind:
        ghost = f"Project {namer.word()}"
        if ghost not in taken_titles:
            drafts["no_such_entity"].append((-1, f"Who leads {ghost}?"))
    out: list[Question] = []
    for kind, pool in drafts.items():
        if len(pool) < per_kind:
            raise RuntimeError(f"{kind}: only {len(pool)} of {per_kind} candidates")
        rng.shuffle(pool)
        for division, text in pool[:per_kind]:
            out.append(Question(f"U{len(out) + 1:03d}", "unanswerable", kind, text, [], "none",
                                "The vault does not contain this information.", [], division))
    return out


def build_questions(seed: int = SEED) -> list[Question]:
    world, notes, registry = make("S", seed)
    _, xl_notes, _ = make("XL", seed)
    texts = {n.title: n.text() for n in notes}
    kinds, division_of = entity_kinds(world)
    rng = random.Random(f"{seed}:questions")

    def chain(hops: int, count: int, prefix: str, type_: str) -> list[Question]:
        refill = random.Random(f"{seed}:questions:{prefix}refill")
        return build_chain_questions(registry, texts, kinds, division_of, hops, count, rng,
                                     refill, prefix, type_)

    questions = chain(1, COUNTS["factoid"], "F", "factoid")
    questions += chain(2, COUNTS["multi-hop-2"], "M2-", "multi-hop")
    questions += chain(3, COUNTS["multi-hop-3"], "M3-", "multi-hop")
    questions += build_crossnote(world, registry, rng, COUNTS["cross-note-per-builder"])
    questions += build_link_questions(world, registry, kinds, rng, COUNTS)
    questions += build_unanswerable(world, registry, rng, COUNTS["unanswerable-per-kind"],
                                    {n.title for n in xl_notes})
    return questions


def main() -> None:
    questions = build_questions()
    out = ROOT / "data" / "questions" / "vault.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
    by_type: dict[str, int] = {}
    for q in questions:
        by_type[q.type] = by_type.get(q.type, 0) + 1
    print(json.dumps({"total": len(questions), **by_type}, indent=2))
    print(f"wrote {Path(out).relative_to(ROOT)}")


if __name__ == "__main__":
    main()

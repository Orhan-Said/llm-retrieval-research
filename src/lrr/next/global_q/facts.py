"""The truth of every global question, computed from the world model behind the vault.

A corpus-wide question's truth changes with every division a vault adds, so it is
computed per size from `lrr.vault.world.build_world`, the same seeded world the notes
were rendered from. Each truth record says which notes state the facts it counts
(`evidence`, one group per note, disjoint), which notes a reader must examine in full
to be sure (`scope_notes`), and for the frequency questions the counts behind it.

Two rules fixed in advance. Ties: a "most" question's truth is every item tied at the
top. Threshold: a "which ... at least t" question takes the smallest t for which
between 1 and `cap` items reach it, `cap = min(MAX_SET, len(vocab) // 3)`, so that
naming the whole vocabulary scores an F1 of at most 0.5 wherever the cap applies.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from lrr.next.global_q.settings import MAX_SET
from lrr.vault.world import (
    LANGUAGES,
    MONITORS,
    OPTIONS,
    RATIONALES,
    ROOT_CAUSES,
    VENDOR_KINDS,
    Division,
)

ES, CRUD = "event sourcing", "a CRUD data model"
VOCABS: dict[str, tuple[str, ...]] = {
    "root_causes": tuple(ROOT_CAUSES), "monitors": tuple(MONITORS),
    "rationales": tuple(RATIONALES), "languages": tuple(LANGUAGES),
    "vendor_kinds": tuple(VENDOR_KINDS),
    "options": tuple(option for pair in OPTIONS for option in pair),
}


def top_tied(counts: Counter[str]) -> list[str]:
    """Every item tied at the highest count, sorted."""
    if not counts:
        return []
    top = max(counts.values())
    return sorted(item for item, count in counts.items() if count == top)


def threshold(counts: Counter[str], cap: int) -> tuple[int, list[str]]:
    """The smallest count t for which between 1 and `cap` items have at least t, and
    those items, sorted. When the top tie alone is larger than the cap, the top tie."""
    for t in sorted(set(counts.values())):
        reached = sorted(item for item, count in counts.items() if count >= t)
        if 1 <= len(reached) <= cap:
            return t, reached
    tied = top_tied(counts)
    return counts[tied[0]], tied


def vocab_cap(vocab: tuple[str, ...]) -> int:
    return min(MAX_SET, len(vocab) // 3)


def all_vocab_f1(k: int, size: int) -> float:
    """The vocab_f1 of an answer that names all `size` entries when `k` are right."""
    return 2 * k / (k + size)


def ranking(counts: dict[str, int]) -> list[str]:
    """Items most first, ties by name."""
    return sorted(counts, key=lambda item: (-counts[item], item))


def record(answer: list[str], evidence: Iterable[Iterable[str]], scope: Iterable[str], *,
           vocab: str | None = None, counts: dict[str, int] | None = None,
           threshold_at: int | None = None, alt: Iterable[str] = ()) -> dict:
    return {"answer": answer, "evidence": [list(group) for group in evidence],
            "scope_notes": sorted(scope),
            "vocab": vocab, "counts": counts, "threshold": threshold_at,
            "alt_evidence": sorted(alt)}


def full_counts(found: Counter[str], vocab: str) -> dict[str, int]:
    """Counts over the whole vocabulary, zeros included, in vocabulary order."""
    return {item: found[item] for item in VOCABS[vocab]}


def frequency(found: Counter[str], vocab: str, keys_of: dict[str, list[str]],
              scope: list[str], rule: str) -> dict:
    """A "most" (rule "top") or "at least t" (rule "threshold") question over a
    vocabulary: the truth set, and as evidence every note that states one of its items."""
    if rule == "top":
        answer, t = top_tied(found), None
    else:
        t, answer = threshold(found, vocab_cap(VOCABS[vocab]))
    notes = [key for item in answer for key in keys_of.get(item, [])]
    return record(answer, ([key] for key in sorted(notes)), scope, vocab=vocab,
                  counts=full_counts(found, vocab), threshold_at=t)


def grouped(pairs: Iterable[tuple[str, str]]) -> dict[str, list[str]]:
    """item -> the keys of the notes that state it."""
    out: dict[str, list[str]] = {}
    for item, key in pairs:
        out.setdefault(item, []).append(key)
    return out


def corpus_facts(world: list[Division]) -> dict[str, dict]:
    """The truth records of the 18 corpus-wide questions, by question id."""
    incidents = [i for d in world for i in d.incidents]
    decisions = [x for d in world for x in d.decisions]
    components = [c for d in world for c in d.components]
    projects = [p for d in world for p in d.projects]
    vendors = [v for d in world for v in d.vendors]
    inc_keys = [i.key for i in incidents]
    dec_keys = [x.key for x in decisions]
    comp_keys = [c.key for c in components]
    causes = grouped((i.root_cause, i.key) for i in incidents)
    detection = grouped((i.detected_by, i.key) for i in incidents)
    chosen = grouped((x.chosen, x.key) for x in decisions)
    rationale = grouped((x.rationale, x.key) for x in decisions)
    kinds = grouped((v.kind, v.key) for v in vendors)
    count = {name: Counter({k: len(v) for k, v in table.items()})
             for name, table in (("cause", causes), ("detection", detection),
                                 ("chosen", chosen), ("rationale", rationale), ("kind", kinds))}
    sev1 = [i.key for i in incidents if i.severity == 1]
    tier1 = [c.key for c in components if c.tier == 1]
    at_risk = [p for p in projects if p.status == "at-risk"]
    reviews = sorted({f"Q3 2024 review ({d.name})" for d in world
                      if any(p.status == "at-risk" for p in d.projects)})
    weighed = [x for x in decisions if {x.chosen, x.rejected} == {ES, CRUD}]
    languages = Counter(c.language for c in components)
    monitor_counts = full_counts(count["detection"], "monitors")
    language_counts = full_counts(languages, "languages")
    every_incident = [[key] for key in inc_keys]
    return {
        "GC01": record([str(len(incidents))], every_incident, inc_keys),
        "GC02": record([str(len(sev1))], ([key] for key in sev1), inc_keys),
        "GC03": record([str(sum(bool(i.follow_up) for i in incidents))],
                       ([i.key, i.follow_up] for i in incidents if i.follow_up), inc_keys),
        "GC04": record([str(len(tier1))], ([key] for key in tier1), comp_keys),
        "GC05": record([str(len(at_risk))], ([p.key] for p in at_risk),
                       [p.key for p in projects], alt=reviews),
        "GC06": record([str(sum(i.duration for i in incidents))], every_incident, inc_keys),
        "GC07": frequency(count["cause"], "root_causes", causes, inc_keys, "threshold"),
        "GC08": frequency(count["detection"], "monitors", detection, inc_keys, "top"),
        "GC09": record(ranking(monitor_counts), every_incident, inc_keys, vocab="monitors",
                       counts=monitor_counts),
        "GC10": frequency(count["chosen"], "options", chosen, dec_keys, "top"),
        "GC11": frequency(count["rationale"], "rationales", rationale, dec_keys, "top"),
        "GC12": record(ranking(language_counts), ([key] for key in comp_keys), comp_keys,
                       vocab="languages", counts=language_counts),
        "GC13": frequency(count["kind"], "vendor_kinds", kinds, [v.key for v in vendors],
                          "threshold"),
        "GC14": record([str(sum(x.chosen == ES for x in weighed))],
                       ([x.key] for x in weighed), dec_keys),
        "GT01": frequency(count["cause"], "root_causes", causes, inc_keys, "threshold"),
        "GT02": frequency(count["detection"], "monitors", detection, inc_keys, "threshold"),
        "GT03": frequency(count["rationale"], "rationales", rationale, dec_keys, "threshold"),
        "GT04": frequency(count["chosen"], "options", chosen, dec_keys, "threshold"),
    }


def division_facts(div: Division) -> dict[str, dict]:
    """The truth records of the division-scoped questions about one division. Every
    incident of a division is on a component its teams own (divisions are closed)."""
    inc_keys = [i.key for i in div.incidents]
    detection = grouped((i.detected_by, i.key) for i in div.incidents)
    sev1 = [i.key for i in div.incidents if i.severity == 1]
    longest = max(div.incidents, key=lambda i: i.duration)
    richest = max(div.projects, key=lambda p: p.budget)
    vendor_keys = [v.key for v in div.vendors]
    return {
        "sev1": record([str(len(sev1))], ([key] for key in sev1), inc_keys),
        "longest": record([longest.key], [[longest.key]], inc_keys),
        "top_detection": frequency(Counter({k: len(v) for k, v in detection.items()}),
                                   "monitors", detection, inc_keys, "top"),
        "vendor_value": record([str(sum(v.contract_value for v in div.vendors))],
                               ([key] for key in vendor_keys), vendor_keys),
        "minutes": record([str(sum(i.duration for i in div.incidents))],
                          ([key] for key in inc_keys), inc_keys),
        "top_budget": record([richest.key], [[richest.key]], [p.key for p in div.projects]),
    }

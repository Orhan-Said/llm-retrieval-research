"""The tables that describe the vaults, the proof, the reproduction, the pre-declared
subsets, the two-note counts and the density sweep. All are descriptive except the
decision rows, which `decision.py` derives from the contrasts and pairs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lrr.next.same_subject.measures import (
    SEEDED,
    carrier_counts,
    count,
    family_of,
    named_projects,
    pooled,
    start_seeded,
)
from lrr.next.same_subject.settings import (
    BASE,
    BASELINE,
    BY_LABEL,
    DECISION,
    EMBEDDER,
    METHOD,
    METRIC,
    SWEEP_LABELS,
)
from lrr.next.same_subject.subsets import SUBSETS, subset_contrast, subset_pair
from lrr.next.same_subject.tables import conditions_for, corpora_of
from lrr.summary_checks import Runs, made_by

TYPES = ("person", "meeting", "log", "component", "vendor", "team", "handbook", "office",
         "division", "review", "incident", "decision", "project")
PASS_FIELDS = ("at", "load1")  # when and under what load; not part of a table


def vaults_lines(vaults: Sequence[dict], published_chunks: Mapping[str, int]) -> list[dict]:
    """One row per variant: its manifest without the per-project objects, mentions by
    carrier type, and its chunk count against the vault it is compared with."""
    out = []
    for row in vaults:
        by_type = row["mentions_by_type"]
        base = published_chunks.get(BASE[row["size"]])
        flat = {k: v for k, v in row.items()
                if not isinstance(v, dict) and k not in PASS_FIELDS}
        out.append({**flat, **{f"mentions_{t}": by_type.get(t, 0) for t in TYPES},
                    "chunks_vs_published": row["chunks"] / base if base else None})
    return out


def plain_lines(rows: Sequence[dict], drop: Sequence[str] = ()) -> list[dict]:
    """Raw rows as table rows, without the pass time and load."""
    return [{k: v for k, v in r.items() if k not in (*PASS_FIELDS, *drop)} for r in rows]


def subsets_lines(runs: Runs, ids: Mapping[str, Sequence[str]]) -> list[dict]:
    """For each corpus and subset: the lead (graph_expand minus hybrid_rerank), its
    change against each vault compared with, and every method against itself there."""
    out = []
    labels = corpora_of(runs)
    against: dict[str, list[str]] = {}
    for (now, _), (then, _) in conditions_for(labels):
        against.setdefault(now, []).append(then)
    for corpus in labels:
        mine = {m: rows for (c, e, m), rows in runs.items() if c == corpus and e == EMBEDDER}
        for subset in SUBSETS:
            chosen = set(ids[subset]) & {r["id"] for rows in mine.values() for r in rows}
            if not chosen:
                continue
            head = {"corpus": corpus, "subset": subset, "role": "descriptive"}
            if METHOD in mine and BASELINE in mine:
                out.append({**head, "base_corpus": "", "kind": "lead", "method": METHOD,
                            "baseline": BASELINE,
                            **subset_pair(mine[METHOD], mine[BASELINE], ids[subset],
                                          METRIC)})
            for base in against.get(corpus, []):
                theirs = {m: r for (c, e, m), r in runs.items() if c == base and e == EMBEDDER}
                if all(m in mine and m in theirs for m in (METHOD, BASELINE)):
                    files = {"now": mine[METHOD], "now_base": mine[BASELINE],
                             "then": theirs[METHOD], "then_base": theirs[BASELINE]}
                    out.append({**head, "base_corpus": base, "kind": "contrast",
                                "method": METHOD, "baseline": BASELINE,
                                **subset_contrast(files, ids[subset], METRIC)})
                for method in (m for m in mine if m in theirs):
                    out.append({**head, "base_corpus": base, "kind": "condition",
                                "method": method, "baseline": method,
                                **subset_pair(mine[method], theirs[method], ids[subset],
                                              METRIC)})
    return out


def two_note_lines(runs: Runs, questions: Mapping[str, dict],
                   mentions: Mapping[str, Mapping[str, str]]) -> list[dict]:
    """Where the start and answer notes of the opaque and alias questions end up, with
    the link seeds and the mention carriers among the top five."""
    out = []
    for (corpus, embedder, method), rows in runs.items():
        has_pool = pooled(rows)
        carried = mentions.get(corpus, {})
        projects = sorted(set(carried.values()))
        families = {r["id"]: family_of(questions[r["id"]]) for r in rows}
        for family in sorted({f for f in families.values() if f}):
            part = [r for r in rows if families[r["id"]] == family]
            seeded = [start_seeded(r, questions[r["id"]]) for r in part]
            carriers = [carrier_counts(r, carried, named_projects(questions[r["id"]],
                                                                  projects)) for r in part]
            pools = [c["carrier_pool"] for c in carriers]
            pool_sum = None if any(p is None for p in pools) else sum(p or 0 for p in pools)
            out.append({"corpus": corpus, "embedder": embedder, "method": method,
                        "questions": family, **count(part, questions, has_pool),
                        "start_seeded": sum(map(bool, seeded)) if method in SEEDED else None,
                        "carrier_top5": sum(c["carrier_top5"] for c in carriers),
                        "same_name_top5": sum(c["same_name_top5"] for c in carriers),
                        "carrier_pool": pool_sum,
                        **made_by(part)})
    return sorted(out, key=lambda r: (r["corpus"], r["embedder"], r["method"], r["questions"]))


def _one(rows: Sequence[Mapping], **wanted: object) -> Mapping | None:
    return next((r for r in rows if all(r.get(k) == v for k, v in wanted.items())), None)


def sweep_lines(vaults: Sequence[dict], pairs: Sequence[Mapping],
                contrasts: Sequence[Mapping]) -> list[dict]:
    """The lead and its change against vault-XL at each density run, all and opaque."""
    out = []
    for label in SWEEP_LABELS:
        vault = _one(vaults, label=label)
        if vault is None:
            continue
        for q in DECISION:
            lead = _one(pairs, corpus=label, method=METHOD, baseline=BASELINE, questions=q,
                        metric=METRIC)
            moved = _one(contrasts, corpus=label, method=METHOD, baseline=BASELINE,
                         base_corpus=BASE[BY_LABEL[label].size], questions=q, metric=METRIC)
            if lead is None or moved is None:
                continue
            out.append({"label": label, "density": vault["density"],
                        "mentions": vault["mentions"], "questions": q, "n": lead["n"],
                        "lead_diff": lead["diff"], "lead_low": lead["low"],
                        "lead_high": lead["high"], "change_diff": moved["diff"],
                        "change_low": moved["low"], "change_high": moved["high"],
                        "change_p": moved["p"], "code": moved["code"],
                        "commit": moved["commit"]})
    return out

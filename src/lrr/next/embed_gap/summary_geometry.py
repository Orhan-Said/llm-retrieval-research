"""Geometry, templates and probe-reproduction tables.

The geometry rows give each query's contrast and neighbourhood; this module turns them
into medians per kind, into the twin flags and rc10 lists the probe tables need, into
descriptive rank correlations with recall, into the templates comparison of vault-L
against MuSiQue, and into the comparison of today's kinds with the published probe.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import median

import numpy as np

from lrr.next.embed_gap.geometry import spearman
from lrr.next.embed_gap.inference import gap, gap_diff
from lrr.next.embed_gap.summary_probe import MAIN_CORPUS, by_kind, matrix, plan_is_index

MEASURES = ("top1_sim", "kth_sim", "rc10", "lid100", "lid20", "lid50")
LINKED = ("rc10", "lid100", "top1_sim")
TEMPLATE_CORPORA = ("vault-L", "musique")
TEMPLATE_STORE = "pgvector-hnsw"
# Today's kinds against the published probe's names for them.
PUBLISHED_KINDS = {"questions/QI": "questions", "held-out": "held-out chunks",
                   "in-index": "in-index chunks"}

GeoKey = tuple[str, str, str]  # corpus, passage variant, kind


def per_query(geometry: Sequence[dict]) -> dict[GeoKey, list[dict]]:
    """Query rows grouped by corpus, passage variant and kind, in query order."""
    groups: dict[GeoKey, list[dict]] = defaultdict(list)
    for row in geometry:
        if not row.get("kind_row"):
            groups[(row["corpus"], row["passage_variant"], row["queries"])].append(row)
    return dict(groups)


def twin_flags(geometry: Sequence[dict]) -> dict[GeoKey, list[bool]]:
    return {key: [bool(r["twin"]) for r in rows] for key, rows in per_query(geometry).items()
            if rows and rows[0]["twin"] is not None}


def rc_lists(geometry: Sequence[dict]) -> dict[GeoKey, list[float]]:
    return {key: [r["rc10"] for r in rows] for key, rows in per_query(geometry).items()}


def _medians(rows: Sequence[dict]) -> dict:
    return {m: median(r[m] for r in rows) if rows and m in rows[0] else None for m in MEASURES}


def geometry_table(geometry: Sequence[dict]) -> list[dict]:
    """Medians per kind, over all its queries and split by chunk position and twin."""
    kind_rows = {(r["corpus"], r["passage_variant"], r["queries"]): r
                 for r in geometry if r.get("kind_row")}
    out = []
    for key, rows in per_query(geometry).items():
        first, centre = rows[0], kind_rows.get(key, {})
        fixed = {"corpus": key[0], "passage_variant": key[1], "queries": key[2],
                 "query_variant": first["query_variant"], "perturb": first["perturb"]}
        splits = [("all", "all", rows)]
        if first["position"] is not None:
            splits += [("first", "all", [r for r in rows if r["position"] == 0]),
                       ("later", "all", [r for r in rows if r["position"] > 0])]
        if first["twin"] is not None:
            splits += [("all", "yes", [r for r in rows if r["twin"]]),
                       ("all", "no", [r for r in rows if not r["twin"]])]
        for position, twin, chosen in splits:
            if chosen:
                out.append({**fixed, "position_group": position, "twin": twin, "n": len(chosen),
                            **_medians(chosen), "centroid_gap": centre.get("centroid_gap"),
                            "centroid_cos": centre.get("centroid_cos")})
    return out


def main_corpus(groups: dict) -> str:
    """The corpus of the main probe: the one asked on headed passages too (XL in the
    full run, the trial's size in a trial)."""
    headed = sorted({key[0] for key in groups if key[3] == "PH"})
    return headed[0] if len(headed) == 1 else MAIN_CORPUS


def geometry_links(probe: Sequence[dict], geometry: Sequence[dict]) -> list[dict]:
    """Descriptive rank correlations between a query's geometry and its recall (mean
    over builds), within the questions and pooled over the P0 kinds of the main
    corpus. No verdict uses them."""
    queries = per_query(geometry)
    out = []
    groups = by_kind(probe)
    main = main_corpus(groups)
    for store, setting in sorted({(k[1], k[2]) for k in groups if k[0] == main}):
        pooled: dict[str, tuple[list[float], list[float]]] = {m: ([], []) for m in LINKED}
        for (corpus, s, v, passage, kind), group in groups.items():
            if (corpus, s, v, passage) != (main, store, setting, "P0"):
                continue
            geo = queries.get((corpus, "P0", kind))
            if geo is None:
                continue
            recall = matrix(group).mean(axis=0)
            for measure in LINKED:
                values = [r[measure] for r in geo]
                pooled[measure][0].extend(values)
                pooled[measure][1].extend(recall.tolist())
                if kind == "questions/QI":
                    out.append({"store": store, "setting": setting, "measure": measure,
                                "scope": "questions", "n": len(values),
                                "rho": spearman(values, recall.tolist())})
        out += [{"store": store, "setting": setting, "measure": m, "scope": "pooled",
                 "n": len(x), "rho": spearman(x, y)} for m, (x, y) in pooled.items() if x]
    return out


def templates_table(probe: Sequence[dict], geometry: Sequence[dict]) -> list[dict]:
    """Held-out minus questions in a pgvector index of vault-L and of MuSiQue, per
    setting, and the difference of the two gaps."""
    groups = by_kind(probe)
    rc = per_query(geometry)
    out = []
    settings = sorted({k[2] for k in groups if k[1] == TEMPLATE_STORE and k[0] in
                       TEMPLATE_CORPORA})
    for setting in settings:
        found = {}
        for corpus in TEMPLATE_CORPORA:
            held = groups.get((corpus, TEMPLATE_STORE, setting, "P0", "held-out"))
            asked = groups.get((corpus, TEMPLATE_STORE, setting, "P0", "questions/QI"))
            if held is None or asked is None:
                continue
            found[corpus] = (matrix(held), matrix(asked))
            rc_h = [r["rc10"] for r in rc.get((corpus, "P0", "held-out"), [])]
            rc_q = [r["rc10"] for r in rc.get((corpus, "P0", "questions/QI"), [])]
            out.append({"corpus": corpus, "setting": setting,
                        "plan_is_index": plan_is_index(held + asked),
                        "questions": float(matrix(asked).mean()),
                        "held_out": float(matrix(held).mean()), **gap(*found[corpus]),
                        "rc10_questions": median(rc_q) if rc_q else None,
                        "rc10_held_out": median(rc_h) if rc_h else None,
                        "rc10_gap": median(rc_h) - median(rc_q) if rc_h and rc_q else None})
        if len(found) == len(TEMPLATE_CORPORA):
            (lh, lq), (mh, mq) = found["vault-L"], found["musique"]
            out.append({"corpus": "vault-L minus musique", "setting": setting,
                        **gap_diff(lh, lq, mh, mq)})
    return out


def probe_reproduce(probe: Sequence[dict], published: Sequence[dict]) -> list[dict]:
    """Today's kinds on P0 builds of the main corpus against the published probe rows:
    mean and build range, whether the new mean falls in the published range, and
    whether the split and the indexed rows are the same."""
    groups = by_kind(probe)
    old: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in published:
        old[(row["store"], row["variant"], row["queries"])].append(row)
    out = []
    for (corpus, store, setting, passage, kind), group in sorted(groups.items()):
        name = PUBLISHED_KINDS.get(kind)
        before = old.get((store, setting, name or ""))
        if corpus != MAIN_CORPUS or passage != "P0" or not before:
            continue
        means = matrix(group).mean(axis=1)
        values = [r["recall@10"] for r in before]
        mean = float(means.mean())
        out.append({"kind": "probe", "corpus": corpus, "store": store, "setting": setting,
                    "queries": kind, "builds": len(group), "mean": mean,
                    "low_build": float(means.min()), "high_build": float(means.max()),
                    "published_mean": float(np.mean(values)), "published_min": min(values),
                    "published_max": max(values),
                    "within_published_range": min(values) <= round(mean, 4) <= max(values),
                    "held_out_hash_equal": group[0]["held_out_hash"] == before[0]["held_out_hash"],
                    "in_index_hash_equal": group[0]["in_index_hash"] == before[0]["in_index_hash"],
                    "indexed_rows": group[0]["indexed_rows"],
                    "published_indexed_rows": before[0]["indexed_rows"],
                    "published_code": before[0]["code"]})
    return out

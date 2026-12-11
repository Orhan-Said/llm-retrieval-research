"""The quality tables, from the ranking rows: recall and MRR with intervals per group,
the paired comparisons each hypothesis reads, the decisions, the 2 by 2 of tokens
against ranking, subgroup interactions, and agreement with the reference rankings.

A key names a store and variant as `store/variant`. Comparisons pair the answerable
questions both sides have, in id order.
"""

from __future__ import annotations

from collections.abc import Iterable
from statistics import fmean

from lrr import stats
from lrr.next.common import paired_row
from lrr.next.pg_bm25 import agreement, decide
from lrr.next.pg_bm25.settings import (
    DECISION_LEVEL,
    LEVEL,
    MARGIN,
    OVERLAP_MIN,
    SIZES,
    SWEEP,
)

METRICS = ("recall@5", "mrr")
GROUPS = ("all", "hyphen_number", "other")
FTS5 = "sqlite-fts5/bm25"
STUDY = "study-hybrid/terms"
LUCENE = "study-hybrid-lucene/terms"
EXTENSIONS = ("pg_textsearch", "paradedb")
# (role, a, b): the hypotheses' pairs first, then the secondary readings.
PAIRS: tuple[tuple[str, str, str], ...] = (
    *(("H1", f"{e}/question", FTS5) for e in EXTENSIONS),
    ("H2a", "postgres-fts/ts_rank_q", "postgres-fts/ts_rank"),
    ("H2b", "postgres-fts-split/fts5tok", FTS5),
    *(("H3", f"{e}-hybrid/question", STUDY) for e in EXTENSIONS),
    ("H4", LUCENE, STUDY),
    *(("H4", f"{e}-hybrid/question", LUCENE) for e in EXTENSIONS),
    ("secondary", "postgres-fts-split/fts5tok-nostop", "reference/fts5-idf-nostop"),
    ("secondary", "pg_textsearch/terms", "pg_textsearch/question"),
    ("secondary", "paradedb/terms", "paradedb/question"),
    *(("secondary", f"{e}/question", "postgres-fts/ts_rank") for e in EXTENSIONS),
    ("secondary", "pg_textsearch-english/question", FTS5),
    ("secondary", "pg_textsearch-english/terms", FTS5),
    ("secondary", "paradedb/terms", FTS5),
    ("secondary", "reference/fts5-idf", FTS5),
    ("secondary", "reference/lucene-idf", "reference/fts5-idf"),
    ("secondary", "pg_textsearch-fts5tok/fts5", "reference/lucene-idf"),
    ("secondary", "paradedb-fts5tok/fts5", "reference/lucene-idf"),
    ("secondary", "pg_textsearch-presplit/terms", "pg_textsearch/question"),
    ("secondary", "postgres-fts-split/presplit", "postgres-fts/ts_rank"),
    ("secondary", "paradedb-stop/question", "paradedb/question"),
    ("secondary", "paradedb-nostem/question", "paradedb/question"),
    *(("secondary", f"pg_textsearch-k{k1}-b{b}/question", "pg_textsearch/question")
      for k1, b in SWEEP),
    *(("secondary", f"{e}-hybrid/terms", STUDY) for e in EXTENSIONS),
    ("secondary", "paradedb-hybrid/question-par2", "paradedb-hybrid/question"),
    *(("secondary", f"pg_textsearch-hybrid-hnsw/question-ef{ef}", "pg_textsearch-hybrid/question")
      for ef in (40, 1000)),
)
# The 2 by 2 of tokens against ranking (B1): (row, ts_rank key, BM25 key).
CELLS = (("english, study's words", "postgres-fts/ts_rank", "pg_textsearch-english/terms"),
         ("english, question", "postgres-fts/ts_rank_q", "pg_textsearch-english/question"),
         ("pre-split text", "postgres-fts-split/presplit", "pg_textsearch-presplit/terms"),
         ("FTS5 tokens", "postgres-fts-split/fts5tok", "reference/fts5-idf"),
         ("FTS5 tokens without stop words", "postgres-fts-split/fts5tok-nostop",
          "reference/fts5-idf-nostop"))
INTERACTIONS = (("postgres-fts/ts_rank_q", "postgres-fts/ts_rank"),
                ("pg_textsearch/terms", "pg_textsearch/question"),
                *((f"{e}/question", FTS5) for e in EXTENSIONS))


def key(row: dict) -> str:
    return f"{row['store']}/{row['variant']}"


def by_size_key(rows: Iterable[dict]) -> dict[tuple[str, str], dict[str, dict]]:
    """(size, key) -> question id -> row."""
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for row in rows:
        out.setdefault((row["size"], key(row)), {})[row["id"]] = row
    return out


def groups_of(row: dict) -> list[str]:
    found = ["all", f"type:{row['type']}"]
    if row["type"] == "link-following":
        found.append(f"link:{row['subtype'].split('/')[0]}")
    found.append("hyphen_number" if row["hyphen_number"] else "other")
    return found


def in_group(row: dict, group: str) -> bool:
    return group in groups_of(row)


def _cell(values: list[float], name: str) -> dict:
    cell = stats.interval(values)
    return {name: cell.mean, f"{name}_low": cell.low, f"{name}_high": cell.high,
            f"{name}_interval": cell.method}


def quality_rows(rankings: list[dict]) -> list[dict]:
    out = []
    for (size, _), rows in by_size_key(rankings).items():
        answered = [r for r in rows.values() if r["answerable"]]
        if not answered:
            continue
        first = answered[0]
        names = list(dict.fromkeys(g for r in answered for g in groups_of(r)))
        for group in names:
            mine = [r for r in answered if in_group(r, group)]
            out.append({"size": size, "part": first["part"], "store": first["store"],
                        "variant": first["variant"], "group": group, "n": len(mine),
                        **_cell([r["recall@5"] for r in mine], "recall@5"),
                        **_cell([r["mrr"] for r in mine], "mrr"),
                        "recall@10": fmean(r["recall@10"] for r in mine),
                        "complete@5": fmean(r["complete@5"] for r in mine)})
    return out


def paired(a: dict[str, dict], b: dict[str, dict], metric: str,
           group: str) -> tuple[list[float], list[float]]:
    ids = sorted(i for i in a.keys() & b.keys()
                 if a[i]["answerable"] and in_group(a[i], group))
    return [a[i][metric] for i in ids], [b[i][metric] for i in ids]


def _pair(size: str, role: str, a_key: str, b_key: str, metric: str, group: str,
          a: dict[str, dict], b: dict[str, dict]) -> dict | None:
    first, second = paired(a, b, metric, group)
    if not first:
        return None
    found = paired_row(first, second)
    decided = role in ("H1", "H3") and metric == "recall@5"
    level = DECISION_LEVEL if decided else LEVEL
    adjusted = stats.paired_diff(first, second, level=level) if decided else found
    return {"size": size, "metric": metric, "group": group, "a": a_key, "b": b_key,
            "role": role, **found, "reading": decide.reading(found["low"], found["high"]),
            "decision_level": level, "decision_low": adjusted["low"],
            "decision_high": adjusted["high"], "decision": None}


def _decide(rows: list[dict]) -> list[dict]:
    """The decision of each hypothesis row (recall@5, group all), from the design's
    rules; other rows keep None."""
    index = {(r["size"], r["a"], r["b"], r["metric"], r["group"]): r for r in rows}
    out = []
    for row in rows:
        decision = None
        if row["metric"] == "recall@5" and row["group"] == "all":
            role, low, high = row["role"], row["decision_low"], row["decision_high"]
            if role == "H1":
                decision = decide.equivalent(low, high, MARGIN)
            elif role == "H3":
                decision = decide.noninferior(low, MARGIN)
            elif role == "H2b":
                decision = high < 0
            elif role == "H2a":
                hyphen = index.get((row["size"], row["a"], row["b"], "recall@5", "hyphen_number"))
                other = index.get((row["size"], row["a"], row["b"], "recall@5", "other"))
                decision = (low > 0 and hyphen is not None and hyphen["low"] > 0
                            and other is not None
                            and decide.equivalent(other["low"], other["high"], MARGIN))
        out.append({**row, "decision": decision})
    return out


def pair_rows(rankings: list[dict]) -> list[dict]:
    found = by_size_key(rankings)
    rows = []
    for size in sorted({s for s, _ in found}, key=_size_order):
        for role, a_key, b_key in PAIRS:
            a, b = found.get((size, a_key)), found.get((size, b_key))
            if a is None or b is None:
                continue
            for metric in METRICS:
                for group in GROUPS:
                    made = _pair(size, role, a_key, b_key, metric, group, a, b)
                    if made is not None:
                        rows.append(made)
    return _attribute(_decide(rows))


def _attribute(rows: list[dict]) -> list[dict]:
    """H4: a lead of an extension's hybrid over the study's is put down to the IDF when
    the study's fusion with Lucene's IDF is ahead too and the extension is within the
    margin of that fusion."""
    index = {(r["size"], r["a"], r["b"], r["metric"], r["group"]): r for r in rows}
    out = []
    for row in rows:
        extra = {}
        if row["role"] == "H3" and row["metric"] == "recall@5" and row["group"] == "all":
            lucene = index.get((row["size"], LUCENE, STUDY, "recall@5", "all"))
            versus = index.get((row["size"], row["a"], LUCENE, "recall@5", "all"))
            extra["attribution"] = (
                "" if row["reading"] != "ahead" or lucene is None or versus is None
                else "idf" if lucene["reading"] == "ahead" and decide.equivalent(
                    versus["low"], versus["high"], MARGIN) else "not all idf")
        out.append({**row, **extra})
    return out


def _size_order(size: str) -> int:
    return SIZES.index(size) if size in SIZES else len(SIZES)


def decision_rows(pairs: list[dict], agreements: list[dict]) -> list[dict]:
    """Per hypothesis and extension: the decision at each size, and whether it holds at
    every size (intersection-union). H1 adds whether mean top10_overlap reached
    OVERLAP_MIN at every size, which the wording "behaves like FTS5's BM25" needs."""
    out = []
    for role, a_key, b_key in PAIRS:
        if role not in ("H1", "H2a", "H2b", "H3"):
            continue
        found = {r["size"]: r for r in pairs if (r["a"], r["b"], r["metric"], r["group"])
                 == (a_key, b_key, "recall@5", "all")}
        row = {"hypothesis": role, "subject": a_key.split("/")[0].removesuffix("-hybrid"),
               "a": a_key, "b": b_key, "sizes": " ".join(sorted(found, key=_size_order)),
               **{f"decision_{s}": found[s]["decision"] if s in found else None for s in SIZES},
               **{f"reading_{s}": found[s]["reading"] if s in found else None for s in SIZES},
               "holds": all(s in found and found[s]["decision"] is True for s in SIZES)}
        if role == "H1":
            overlap = {r["size"]: r["top10_overlap"] for r in agreements
                       if f"{r['store']}/{r['variant']}" == a_key}
            row["overlap_min"] = min(overlap.values()) if overlap else None
            row["behaves_like_fts5"] = (row["holds"] and all(
                overlap.get(s, 0.0) >= OVERLAP_MIN for s in SIZES))
        out.append(row)
    return out


def agreement_rows(rankings: list[dict]) -> list[dict]:
    found = by_size_key(rankings)
    out = []
    for (size, name), rows in found.items():
        first = next(iter(rows.values()))
        reference = STUDY if "hybrid" in first["store"] else FTS5
        if name == reference or (size, reference) not in found:
            continue
        mine = sorted(rows.values(), key=lambda r: r["id"])
        ref = list(found[(size, reference)].values())
        overlap = stats.interval(agreement.overlaps(mine, ref))
        out.append({"size": size, "part": first["part"], "store": first["store"],
                    "variant": first["variant"], "reference": reference,
                    **agreement.agreement_row(mine, ref), "top10_overlap_low": overlap.low,
                    "top10_overlap_high": overlap.high})
    return out


def decomposition_rows(rankings: list[dict]) -> list[dict]:
    found = by_size_key(rankings)
    out = []
    for size in sorted({s for s, _ in found}, key=_size_order):
        for name, ts_key, bm25_key in CELLS:
            row: dict = {"size": size, "row": name, "ts_rank": ts_key, "bm25": bm25_key}
            for column, k in (("ts_rank", ts_key), ("bm25", bm25_key)):
                rows = found.get((size, k), {})
                values = [r["recall@5"] for r in rows.values() if r["answerable"]]
                cell = stats.interval(values) if values else None
                row |= {f"{column}_recall@5": cell.mean if cell else None,
                        f"{column}_low": cell.low if cell else None,
                        f"{column}_high": cell.high if cell else None}
            out.append(row | _share(found, size, ts_key))
    return out


def _share(found: dict, size: str, ts_key: str) -> dict:
    """H2a's share of the gap: ts_rank_q - ts_rank over FTS5 - ts_rank, with the shares
    of the interval's ends."""
    if ts_key != "postgres-fts/ts_rank_q":
        return {}
    q, t, f = (found.get((size, k)) for k in (ts_key, "postgres-fts/ts_rank", FTS5))
    if q is None or t is None or f is None:
        return {}
    a, b = paired(q, t, "recall@5", "all")
    ref, base = paired(f, t, "recall@5", "all")
    if not a or not ref:
        return {}
    diff = paired_row(a, b)
    gap = fmean(ref) - fmean(base)
    if gap == 0:
        return {"gap": 0.0}
    return {"gap": gap, "share_of_gap": decide.share(diff["diff"], gap),
            "share_low": decide.share(diff["low"], gap),
            "share_high": decide.share(diff["high"], gap)}


def interaction_rows(rankings: list[dict]) -> list[dict]:
    found = by_size_key(rankings)
    out = []
    for size in sorted({s for s, _ in found}, key=_size_order):
        for a_key, b_key in INTERACTIONS:
            a, b = found.get((size, a_key)), found.get((size, b_key))
            if a is None or b is None:
                continue
            hyphen = [x - y for x, y in zip(*paired(a, b, "recall@5", "hyphen_number"),
                                            strict=True)]
            other = [x - y for x, y in zip(*paired(a, b, "recall@5", "other"), strict=True)]
            if not hyphen or not other:
                continue
            diff, low, high = decide.interaction(hyphen, other)
            out.append({"size": size, "pair": f"{a_key} - {b_key}", "n_hyphen": len(hyphen),
                        "n_other": len(other), "diff_hyphen": fmean(hyphen),
                        "diff_other": fmean(other), "interaction": diff, "low": low,
                        "high": high})
    return out

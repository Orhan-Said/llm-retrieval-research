"""The summary tables of the real-vault follow-up, rebuilt from its raw rows.

    python -m lrr.next.real_vault.summary

Writes results/summary/next_real_vault__<table>.csv (or under LRR_NEXT_RESULTS):
corpus, pools, protocol, overlap, retrieval, pairs, power, reproduction. Every raw
file must come from one `run final` (one code version, one start time, one question
file per version), so a file left from an earlier run cannot be mixed in. A pair's verdict reads its
unadjusted interval, as the report does elsewhere: ahead only if low > 0, behind only
if high < 0, otherwise not measurable; Holm's adjusted p sits beside the two primary
comparisons, and `mde80` comes from the power table only.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import median

from lrr import stats
from lrr.next.common import (
    holm,
    paired_row,
    raw_names,
    read_rows,
    remove_tables,
    same_code,
    write_table,
)
from lrr.next.real_vault.settings import (
    BUDGETS,
    CORPUS,
    PLAN,
    PRIMARY_PAIRS,
    REFERENCE_SOURCE,
    SLUG,
)
from lrr.summary import DECIMALS, cells

METRICS = ("recall@5", "complete@5", "mrr", "recall@10", "ndcg@10", "shown_recall@5",
           "shown_passage_recall@5")
POOL_METRICS = ("pool_recall", "seed_recall", "linked_recall")
PAIR_METRICS = ("recall@5", "complete@5", "mrr", "shown_passage_recall@5")
NINE_PAIRS = (*PRIMARY_PAIRS, ("graph_expand", "hybrid_rerank_p80"))
PAIRS = {"primary": NINE_PAIRS, "nocode": NINE_PAIRS,
         **{c: ((f"graph_expand_b{b}", f"hybrid_rerank_p{b}"),) for c, b in BUDGETS.items()}}
# The reference row of mde80: vault-S under the multi-hop mapping, at the questions per
# type the v2 file holds, so a shortfall reads the floor of the size it has.
REFERENCE = {"source": REFERENCE_SOURCE, "mapping": "multi-hop", "counts": "v2",
             "metric": "recall@5"}
PROVENANCE = ("chunk", "child", "docs_commit", "notes_sha", "run_at", "run_load1")
Runs = dict[tuple[str, str, str], list[dict]]


def verdict(row: dict) -> str:
    if row["low"] > 0:
        return "ahead"
    if row["high"] < 0:
        return "behind"
    return "not measurable"


def _round(row: dict) -> dict:
    return {k: round(v, DECIMALS) if isinstance(v, float) else v for k, v in row.items()}


def pair_row(mine: list[dict], theirs: list[dict], metric: str) -> dict:
    """The paired comparison on the same questions in the same order, with a verdict."""
    if [r["id"] for r in mine] != [r["id"] for r in theirs]:
        raise ValueError("a pair must cover the same questions in the same order")
    row = _round(paired_row([r[metric] for r in mine], [r[metric] for r in theirs]))
    return {**row, "verdict": verdict(row)}


def subsets(rows: list[dict]) -> dict[str, list[dict]]:
    """All questions, each type, each family, the questions whose answer is not inside
    code (the second reading of the nocode condition in the design), and the questions whose
    every group has a span this condition's text still holds: `answer_in_code` reads
    blanked code, inline spans too, while nocode drops fenced lines only, so the
    passage measure is read on `passage_located` as well."""
    out: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        out["all"].append(row)
        out[f"type:{row['type']}"].append(row)
        out[f"family:{row['family']}"].append(row)
        if not row.get("answer_in_code"):
            out["not_in_code"].append(row)
        if "groups" in row and row["passage_groups"] == row["groups"]:
            out["passage_located"].append(row)
    return dict(out)


def load_runs() -> Runs:
    runs: Runs = {}
    for name in raw_names(SLUG, f"{CORPUS}__"):
        _, condition, version, method = name.split("__")
        runs[(condition, version.removeprefix("q"), method)] = sorted(
            read_rows(SLUG, name), key=lambda r: r["id"])
    return runs


def retrieval_table(runs: Runs) -> list[dict]:
    made = same_code(*runs.values())
    out = []
    for (condition, version, method), rows in sorted(runs.items()):
        for name, part in subsets(rows).items():
            line: dict = {"condition": condition, "questions_version": version,
                          "method": method, "questions": name, "n": len(part)}
            for metric in METRICS + POOL_METRICS:
                present = all(metric in r for r in part)
                line |= cells(metric, [r[metric] for r in part] if present else None)
            beyond = [r["pool_beyond_seeds"] for r in part if "pool_beyond_seeds" in r]
            line["pool_beyond_seeds"] = round(sum(beyond) / len(beyond), DECIMALS) if beyond \
                else None
            chunks = [r["pool_chunks"] for r in part if "pool_chunks" in r]
            line["pool_chunks"] = median(chunks) if chunks else None
            out.append(line | made)
    return out


def _reference(power: list[dict], method: str, baseline: str) -> float | None:
    found = [r["mde80"] for r in power
             if r["method"] == method and r["baseline"] == baseline
             and all(r[k] == v for k, v in REFERENCE.items())]
    return round(found[0], DECIMALS) if found else None


def pairs_table(runs: Runs, power: list[dict]) -> list[dict]:
    made = same_code(*runs.values())
    out = []
    for (condition, version, method), rows in sorted(runs.items()):
        for mine, theirs in PAIRS.get(condition, ()):
            if method != mine or (condition, version, theirs) not in runs:
                continue
            base = {r["id"]: r for r in runs[(condition, version, theirs)]}
            for name, part in subsets(rows).items():
                other = [base[r["id"]] for r in part]
                for metric in PAIR_METRICS:
                    line = {"condition": condition, "questions_version": version,
                            "method": mine, "baseline": theirs, "questions": name,
                            "metric": metric, **pair_row(part, other, metric)}
                    primary = ((condition, version, name, metric) == ("primary", "2", "all",
                                                                      "recall@5")
                               and (mine, theirs) in PRIMARY_PAIRS)
                    line["primary"] = primary
                    line["mde80"] = (_reference(power, mine, theirs)
                                     if (mine, theirs) in PRIMARY_PAIRS and name == "all"
                                     and metric == "recall@5" else None)
                    out.append(line | made)
    first = [i for i, row in enumerate(out) if row["primary"]]
    adjusted = holm([out[i]["p"] for i in first]) if first else []
    for i, p in zip(first, adjusted, strict=True):
        out[i] = {**out[i], "p_holm": round(p, DECIMALS)}
    return out


def _cell(name: str, values: list[float], bounded: bool) -> dict:
    if not values:
        return {name: None, f"{name}_low": None, f"{name}_high": None}
    cell = stats.interval(values, bounded=bounded)
    return {name: round(cell.mean, DECIMALS), f"{name}_low": round(cell.low, DECIMALS),
            f"{name}_high": round(cell.high, DECIMALS)}


def overlap_table(rows: list[dict]) -> list[dict]:
    """Mean and interval per question set: overlap, span_overlap and names_title are
    shares (Wilson); excess_overlap lies in [-1, 1] and gets the bootstrap."""
    made = same_code(rows)
    by_set: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_set[row["set"]].append(row)
    out = []
    for name, part in by_set.items():
        groups = {"all": part, **{f"family:{f}": [r for r in part if r["family"] == f]
                                  for f in sorted({r["family"] for r in part})}}
        for label, group in groups.items():
            spans = [r["span_overlap"] for r in group if r["span_overlap"] is not None]
            out.append({"set": name, "questions": label, "n": len(group),
                        **_cell("overlap", [r["overlap"] for r in group], True),
                        **_cell("excess_overlap", [r["excess_overlap"] for r in group], False),
                        **_cell("span_overlap", spans, True),
                        **_cell("names_title", [r["names_title"] for r in group], True),
                        "max_shared_run": round(sum(r["max_shared_run"] for r in group)
                                                / len(group), DECIMALS)} | made)
    return out


def protocol_table(rows: list[dict]) -> list[dict]:
    """The funnel per type, and one row over all types naming the models and whether
    the writer and every checker came from one vendor."""
    made = same_code(rows)
    slots = [r for r in rows if r["record"] == "slot"]
    judged = [r for r in rows if r["record"] == "adjudication"]
    asked = [r for r in rows if r["record"] == "question"]
    out = []
    for type_, subtype, planned, _ in PLAN:
        mine = [r for r in slots if r["subtype"] == subtype]
        adj = [r for r in judged if r["subtype"] == subtype]
        v2 = [r for r in asked if r["subtype"] == subtype and r["version"] == "2"]
        categories = defaultdict(int)
        for r in mine:
            categories[r["category"]] += 1
        out.append({
            "type": type_, "subtype": subtype, "planned": planned,
            "drafted": sum(1 for r in mine if r["writer_attempts"] > 0),
            "unwritable": categories["unwritable"],
            "failed_wording": categories["failed_wording"],
            "failed_answerer": categories["failed_answerer"],
            "failed_necessity": categories["failed_necessity"],
            "failed_single_note": categories["single_note"],
            "waiting": sum(1 for r in mine if r["status"] == "waiting"),
            "kept_v1": sum(1 for r in asked if r["subtype"] == subtype and r["version"] == "1"),
            "left_out_single_note": sum(1 for r in adj if r["left_out_single_note"]),
            "kept": len(v2),
            "added_challenger": sum(r["added_challenger"] for r in mine if r["status"] == "kept"),
            "added_pooled": sum(r["added_pooled"] for r in adj),
            "quotes_rejected": sum(r["quotes_rejected"] for r in mine + adj),
            "spans_rejected": sum(r["spans_rejected"] for r in mine),
            "comparers": sum(r["comparers"] for r in mine),
            "answer_in_code": sum(1 for r in v2 if r["answer_in_code"]),
            "index_linkers": sum(r["index_linkers"] for r in v2),
            "linkers": sum(r["linkers"] for r in v2)} | made)
    totals = {k: sum(r[k] for r in out) for k in out[0] if isinstance(out[0][k], int)}
    vendors = sorted({v for r in asked for v in r["vendors"].split()})
    out.append({"type": "all", "subtype": "all", **totals,
                "writer_models": " ".join(sorted({r["writer_model"] for r in asked})),
                "checker_models": " ".join(sorted({m for r in asked
                                                   for m in r["checker_models"].split()})),
                "vendors": " ".join(vendors), "same_vendor": len(vendors) == 1} | made)
    return out


def _plain(rows: list[dict]) -> list[dict]:
    """Raw rows as table rows: the shared provenance dropped, code and commit kept."""
    return [_round({k: v for k, v in r.items() if k not in PROVENANCE}) for r in rows]


def one_run(everything: dict[str, list[dict]]) -> None:
    """Every raw file comes from one `run final`: one code version, one start time,
    and per question version one question file. A file left from an earlier run, or
    from a stage run again alone, is refused rather than mixed in."""
    rows = [row for part in everything.values() for row in part]
    if not rows:
        return
    same_code(rows)
    starts = sorted({str(row.get("run_at")) for row in rows})
    if len(starts) > 1:
        stale = sorted(name for name, part in everything.items()
                       if {str(row.get("run_at")) for row in part} != {starts[-1]})
        raise ValueError(f"raw rows of more than one final run ({', '.join(starts)}); "
                         f"not from the last: {', '.join(stale)}. Run final in full again")
    shas: dict[str, set[str]] = defaultdict(set)
    for name, part in everything.items():
        if name.startswith(f"{CORPUS}__"):
            for row in part:
                shas[row["questions_version"]].add(row["questions_sha"])
    for version, found in sorted(shas.items()):
        if len(found) > 1:
            raise ValueError(f"questions version {version} was scored against {len(found)} "
                             "question files; run final in full again")


def tables() -> dict[str, list[dict]]:
    one_run({name: read_rows(SLUG, name) for name in raw_names(SLUG)})
    runs = load_runs()
    power = read_rows(SLUG, "power")
    raw = {name: read_rows(SLUG, name) for name in ("corpus", "pools", "protocol", "overlap",
                                                    "reproduction", "pool_input")}
    return {"corpus": _plain(raw["corpus"]), "pools": _plain(raw["pools"]),
            "protocol": protocol_table(raw["protocol"]) if raw["protocol"] else [],
            "overlap": overlap_table(raw["overlap"]) if raw["overlap"] else [],
            "retrieval": retrieval_table(runs) if runs else [],
            "pairs": pairs_table(runs, power) if runs else [],
            "power": _plain(power),
            "reproduction": _plain(raw["reproduction"] + raw["pool_input"])}


def main() -> None:
    built = tables()
    remove_tables(SLUG)
    for name, rows in built.items():
        path = write_table(SLUG, name, rows)
        print(f"{name}: {len(rows)} rows" + (f", {path}" if path else ", none"), flush=True)


if __name__ == "__main__":
    main()

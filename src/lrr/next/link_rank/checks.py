"""The check rows: what must hold for the comparisons to mean what they say.

Each function returns one row (`check`, corpus, method, n, passed, differing, value) and
the caller adds the code version. A failed check does not stop a run: its row is the
record, and the report reads it.

- reproduction: the re-run references against the published rows.
- same_pool: every new method scored graph_expand's candidate list.
- beta0: the bonus order at beta 0 equals the plain order (sigmoid against logit).
- offline_equals_online: the sweep's offline order at a method's own setting.
- seed_logit_drift: length-sorted batching moves seed-chunk logits when prefixes change
  the batches; the largest move.
- counts: truncated pairs, ties among the ten best logits, capped sentences, sources
  without a sentence.
- latency_correct: the timed methods return the quality rows' docs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lrr.next.common import reproduce_row
from lrr.next.link_rank.bonus import offline_docs
from lrr.next.link_rank.settings import DEPTH

MANY = 12  # ids listed in a row before it says how many more


def listed(ids: Sequence[str]) -> str:
    more = f" and {len(ids) - MANY} more" if len(ids) > MANY else ""
    return " ".join(ids[:MANY]) + more


def check_row(check: str, rows: Sequence[Mapping], n: int, differing: Sequence[str],
              value: object, **extra: object) -> dict:
    first = rows[0] if rows else {}
    return {"check": check, "corpus": first.get("corpus"), "method": first.get("method"),
            "n": n, "passed": n - len(differing), "differing": listed(differing),
            "value": value, **extra}


def _by_id(rows: Sequence[Mapping]) -> dict[str, Mapping]:
    return {row["id"]: row for row in rows}


def reproduction(corpus: str, method: str, published_rows: list[dict], rerun: list[dict],
                 fields: tuple[str, ...]) -> dict:
    """`lrr.next.common.reproduce_row` over docs and every score field."""
    found = reproduce_row(published_rows, rerun, fields)
    return {"check": "reproduction", "corpus": corpus, "method": method,
            "n": found["compared"], "passed": found["equal"],
            "differing": found["differing"], "value": found["max_abs_diff"],
            "reproduces": found["reproduces"], "only_published": found["only_published"],
            "only_rerun": found["only_rerun"], "published_code": found["published_code"],
            "published_commit": found["published_commit"],
            "vault_sha": rerun[0].get("vault_sha") if rerun else None}


def same_pool(rows: Sequence[Mapping], reference: Sequence[Mapping]) -> dict:
    """Pool notes, candidate count and candidate chunks equal graph_expand's."""
    ref = _by_id(reference)
    keys = ("pool", "candidates", "chunks")
    shared = [r for r in rows if r["id"] in ref]
    differing = [r["id"] for r in shared
                 if any(r["trace"].get(k) != ref[r["id"]]["trace"].get(k) for k in keys)]
    return check_row("same_pool", rows, len(shared), differing, None)


def beta0(rows: Sequence[Mapping], reference: Sequence[Mapping]) -> dict:
    """The offline order at beta 0 from these logits equals the reference's docs."""
    ref = _by_id(reference)
    shared = [r for r in rows if r["id"] in ref]
    differing = [r["id"] for r in shared
                 if offline_docs(r["trace"], 1, 0.0)[:DEPTH] != ref[r["id"]]["docs"]]
    return check_row("beta0", rows, len(shared), differing, None)


def offline_equals_online(rows: Sequence[Mapping], top: int, beta: float) -> dict:
    differing = [r["id"] for r in rows if offline_docs(r["trace"], top, beta)[:DEPTH]
                 != r["docs"]]
    return check_row("offline_equals_online", rows, len(rows), differing, None,
                     top=top, beta=beta)


def seed_logit_drift(rows_context: Sequence[Mapping], rows_plain: Sequence[Mapping]) -> dict:
    """Largest absolute difference between the logits of seed chunks (never prefixed)
    in link_context and link_bonus on the same question; a question passes when there
    is none."""
    plain = _by_id(rows_plain)
    largest, differing, n = 0.0, [], 0
    for row in rows_context:
        if row["id"] not in plain:
            continue
        n += 1
        trace, other = row["trace"], plain[row["id"]]["trace"]
        seeds = set(trace["seeds"])
        gaps = [abs(a - b) for doc, a, b in zip(trace["chunk_docs"], trace["logits"],
                                                other["logits"], strict=True) if doc in seeds]
        gap = max(gaps, default=0.0)
        largest = max(largest, gap)
        if gap > 0:
            differing.append(row["id"])
    return check_row("seed_logit_drift", rows_context, n, differing, largest,
                     against=rows_plain[0]["method"] if rows_plain else None)


def _tied(logits: Sequence[float]) -> bool:
    best = sorted(logits, reverse=True)[:DEPTH]
    return len(set(best)) < len(best)


def counts(rows: Sequence[Mapping]) -> list[dict]:
    """Per method: truncated pairs (summed), questions with a tie among the ten best
    logits, and notes with a capped sentence or a source without one. `passed` counts
    questions with none of the thing counted."""
    traces = [r["trace"] for r in rows]
    with_logits = [r for r in rows if "logits" in r["trace"]]
    tied = [r["id"] for r in with_logits if _tied(r["trace"]["logits"])]
    truncated = [r["id"] for r in rows if r.get("reranker_truncated")]
    capped = [r["id"] for r in rows if r["trace"].get("capped")]
    missing = [r["id"] for r in rows if r["trace"].get("no_sentence")]
    return [
        check_row("truncated", rows, len(rows), truncated,
                  sum(r.get("reranker_truncated", 0) for r in rows)),
        check_row("ties_top10", rows, len(with_logits), tied, len(tied)),
        check_row("capped", rows, len(rows), capped,
                  sum(len(t.get("capped", [])) for t in traces)),
        check_row("no_sentence", rows, len(rows), missing,
                  sum(len(t.get("no_sentence", [])) for t in traces)),
    ]


def latency_correct(corpus: str, method: str, sample_docs: Mapping[str, list[str]],
                    disk_rows: Sequence[Mapping], code: str) -> dict:
    """The docs of the correctness run against the quality rows on disk. Rows of
    another code are not comparable, and every question is then counted as differing."""
    disk = _by_id(disk_rows)
    shared = sorted(i for i in sample_docs if i in disk)
    comparable = bool(disk_rows) and all(r["code"] == code for r in disk_rows)
    differing = list(shared) if not comparable else [
        i for i in shared if disk[i]["docs"] != sample_docs[i]]
    return {**check_row("latency_correct", [], len(shared), differing, None),
            "corpus": corpus, "method": method, "comparable": comparable,
            "sampled": len(sample_docs)}

"""How an arm reached its answers, per question group: the columns of
generation.csv that are not scores or spend.

They are read from the good rows only: a failed attempt wrote no reply to parse,
truncate or decline. A group whose questions all failed has no good rows, and these
columns are then empty rather than zero.
"""

from __future__ import annotations

from statistics import mean

from lrr.stats import percentile

TRUNCATED_FIELD = "truncated"  # set by lrr.run_generation when a call stopped on max_tokens


def call_tokens(calls: list[dict]) -> tuple[int, int]:
    """Input tokens (fresh, cache read and cache write) and output tokens of some calls."""
    return (sum(c["fresh_input"] + c["cache_read"] + c["cache_write"] for c in calls),
            sum(c["output"] for c in calls))


def query_failed(row: dict) -> bool:
    """text2sql's SQL was rejected twice and the arm wrote NOT_FOUND itself."""
    return bool(row.get("trace", {}).get("query_failed"))


def declined_on_purpose(row: dict) -> float:
    """1 for a NOT_FOUND to an unanswerable question that the model chose, 0 for a
    wrong answer or a NOT_FOUND written because a query failed (it decided nothing)."""
    return float(row["em"] == 1.0 and not query_failed(row))


def declined_correctly(repeats: dict[int, dict[str, dict]], ids: set[str],
                       never: set[str]) -> float | None:
    """Mean over questions of each one's mean over repeats; a question no repeat
    answered counts 0, as in the exact-match mean."""
    per = []
    for i in sorted(ids):
        values = [declined_on_purpose(rows[i]) for rows in repeats.values() if i in rows]
        if values:
            per.append(mean(values))
        elif i in never:
            per.append(0.0)
    return round(mean(per), 4) if per else None


def optional_mean(rows: list[dict], field: str, digits: int = 4) -> float | None:
    values = [r[field] for r in rows if r.get(field) is not None]
    return round(mean(values), digits) if values else None


def answered(part: list[dict]) -> dict:
    """Abstention, context size and latency over the good rows."""
    if not part:
        return {"abstained": None, "context_tokens": None, "p50_s": None, "p95_s": None}
    return {"abstained": round(mean(r["abstained"] for r in part), 4),
            "context_tokens": round(mean(r["context_tokens"] for r in part)),
            "p50_s": round(percentile([r["total_s"] for r in part], 0.5), 3),
            "p95_s": round(percentile([r["total_s"] for r in part], 0.95), 3)}


def behaviour(part: list[dict], repeats: dict[int, dict[str, dict]], ids: set[str],
              never: set[str], kind: str) -> dict:
    """Share of replies with an ANSWER line; replies cut at max_tokens; for text2sql,
    queries that failed and declines that were decisions; and, in place of rank
    metrics for the agents (whose notes are not a ranking), the evidence they were
    shown and how many tools they called. A column that does not apply is None."""
    sql = [r for r in part if "query_failed" in r.get("trace", {})]
    return {"parsed": round(mean(float(r["parsed"]) for r in part), 4) if part else None,
            "truncated": sum(bool(r.get(TRUNCATED_FIELD)) for r in part),
            "query_failed": sum(query_failed(r) for r in sql) if sql else None,
            "declined_correctly": (declined_correctly(repeats, ids, never)
                                   if kind == "unanswerable" else None),
            "recall@5": optional_mean(part, "recall@5"),
            "evidence_shown": optional_mean(part, "evidence_shown"),
            "notes_shown": optional_mean(part, "notes_shown", 2),
            "tool_calls": optional_mean(part, "tool_calls", 2)}

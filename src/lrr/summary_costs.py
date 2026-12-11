"""costs.csv: everything the study paid for, one row per file of paid calls.

Three stages pay: the answers (one row per corpus, arm and repeat), the one-off
knowledge-graph build that kg_rag needs (one row per corpus, next to kg_rag), and
the judge (one row per corpus, arm, repeat and judge model). Every recorded call
counts, failed attempts included: a failed answer row carries the calls it paid
for (lrr.run_generation.error_row), a graph chunk that failed to parse still paid
for its call (lrr.arms.kg.build_cost), and a judge row's usd is every attempt at it
(lrr.judge_rows.merge). The sum of the usd column is the total spent.

Columns that a stage does not record are empty: the graph and judge rows have no
token counts here, and only answer rows count failed rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from lrr.summary_behaviour import call_tokens

if TYPE_CHECKING:
    from lrr.summary_generation import Generation

ANSWERS, GRAPH, JUDGE = "answers", "graph build", "judge"


def cost_row(stage: str, corpus: str, arm: str, repeat: int | None, model: str | None,
             usd: float, **more: object) -> dict:
    """Every column in the same order, so the stages share one CSV header."""
    columns = {"questions": None, "llm_calls": None, "failed_rows": None, "failed_usd": None,
               "input_tokens": None, "cache_read_tokens": None, "output_tokens": None,
               "llm_seconds": None}
    return {"stage": stage, "corpus": corpus, "arm": arm, "repeat": repeat, "model": model,
            "usd": round(usd, 4), **columns, **more}


def answer_costs(loaded: Generation) -> list[dict]:
    out = []
    for (corpus, arm, repeat), rows in loaded.files.items():
        calls = [c for r in rows for c in r.get("calls", [])]
        failed = [r for r in rows if r.get("error")]
        fresh, output = call_tokens(calls)
        models = sorted({c["model"] for c in calls})
        out.append(cost_row(
            ANSWERS, corpus, arm, repeat, ",".join(models) or None,
            sum(r.get("usd", 0.0) for r in rows),
            questions=len(loaded.runs[corpus, arm][repeat]), llm_calls=len(calls),
            failed_rows=len(failed), failed_usd=round(sum(r.get("usd", 0.0) for r in failed), 4),
            input_tokens=fresh, cache_read_tokens=sum(c["cache_read"] for c in calls),
            output_tokens=output, llm_seconds=round(sum(c["seconds"] for c in calls), 1)))
    return out


def graph_corpora() -> list[str]:
    """The corpora that have a knowledge graph, built in full or in part."""
    from lrr.arms import kg  # loads torch; only the summaries that need it pay for that

    return [p.name.removesuffix("__triples.jsonl") for p in sorted(kg.OUT.glob("*__triples.jsonl"))]


def graph_builds() -> dict[str, float]:
    """Each corpus's one-off knowledge-graph cost, every paid extraction call included."""
    from lrr.arms import kg

    return {corpus: round(kg.build_cost(corpus)["usd"], 4) for corpus in graph_corpora()}


def graph_costs() -> list[dict]:
    from lrr.arms import kg

    return [cost_row(GRAPH, corpus, "kg_rag", None, None, built["usd"], llm_calls=built["calls"])
            for corpus in graph_corpora() for built in [kg.build_cost(corpus)]]


def judge_costs(judged: dict[tuple[str, str, int, str], dict[str, dict]]) -> list[dict]:
    """From lrr.summary_judge.load_judged: one merged row per question judged."""
    return [cost_row(JUDGE, corpus, arm, repeat, judge, sum(r["usd"] for r in rows.values()),
                     questions=len(rows))
            for (corpus, arm, repeat, judge), rows in sorted(judged.items())]


def cost_table(loaded: Generation,
               judged: dict[tuple[str, str, int, str], dict[str, dict]]) -> list[dict]:
    """Answers, then each graph build after the answers of its corpus's kg_rag arm
    (or at the end if kg_rag has none), then the judge."""
    out = answer_costs(loaded)
    for graph in graph_costs():
        at = max((n for n, r in enumerate(out)
                  if r["arm"] == "kg_rag" and r["corpus"] == graph["corpus"]), default=len(out) - 1)
        out.insert(at + 1, graph)
    return out + judge_costs(judged)

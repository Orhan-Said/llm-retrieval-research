"""The latency pass: what showing the link sentence costs per query, and where.

The rounds are `lrr.retrieval.latency.measure`: every timed method answers the same
seeded sample in every round, the method order rotates with question and round, and a
warm-up round is dropped. `measure_round` throws the returned `Retrieved` away, so each
timed retriever, references too (all pay the same wrapper cost), is wrapped in a
recorder that, inside the timed call, only pops `_inputs` from the trace and appends the
method, question id, round and stage times to a list. The new methods time their own
stages (seeds, context, rerank, order); graph_expand records none, so link_bonus's
rerank stage (plain inputs, same pool) stands for graph_expand's reranker cost.

Before the rounds, each timed method answers the sample once and its docs are compared
with the quality rows on disk (a check row; it does not stop the run, since MPS scores
may differ across processes).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from lrr.next.common import raw_path, read_rows, write_rows
from lrr.next.link_rank import checks
from lrr.next.link_rank.methods import registry
from lrr.next.link_rank.settings import EMBEDDER, LATENCY_METHODS, SEED, SLUG
from lrr.retrieval import latency
from lrr.retrieval.index import Index
from lrr.retrieval.methods import Retrieved

Retrieve = Callable[..., Retrieved]


def recorder(retrievers: Mapping[str, Retrieve], questions: Sequence[Mapping]
             ) -> tuple[dict[str, Retrieve], list[dict]]:
    """Wrapped retrievers and the list their calls append to. The round of a call is
    how many calls that method had on that question before (0 is the warm-up). A call
    that raises is counted and recorded without stage times before the error goes on to
    `measure_round`, so the calls after it keep their own round."""
    ids = {q["question"]: q["id"] for q in questions}
    records: list[dict] = []
    calls: dict[tuple[str, str], int] = {}

    def wrap(name: str, retrieve: Retrieve) -> Retrieve:
        def recorded(index: Index, question: str, *args, **kwargs) -> Retrieved:
            key = (name, ids[question])
            calls[key] = calls.get(key, -1) + 1
            record = {"method": name, "id": key[1], "round": calls[key], "ms": None}
            try:
                result = retrieve(index, question, *args, **kwargs)
            except Exception:
                records.append(record)
                raise
            result.trace.pop("_inputs", None)
            records.append({**record, "ms": result.trace.get("ms")})
            return result
        return recorded

    return {name: wrap(name, retrieve) for name, retrieve in retrievers.items()}, records


def correctness(index: Index, sample: Sequence[Mapping], retrievers: Mapping[str, Retrieve],
                code: str) -> list[dict]:
    """One untimed answer per method and sampled question, held against the quality
    rows of the same corpus on disk."""
    out = []
    for name, retrieve in retrievers.items():
        docs = {q["id"]: retrieve(index, q["question"]).docs for q in sample}
        disk = read_rows(SLUG, f"{index.corpus}__{name}__{EMBEDDER}")
        out.append(checks.latency_correct(index.corpus, name, docs, disk, code))
    return out


def run_latency(index: Index, questions: list[dict], rounds: int, per_type: int,
                base: Mapping) -> None:
    """Correctness rows, then the rounds, then the stage records. Exits non-zero after
    writing when any timed query failed."""
    sample = latency.sample(questions, per_type, SEED)
    factories = registry(index.corpus)
    retrievers = {name: factories[name]() for name in LATENCY_METHODS}
    head = {"corpus": index.corpus, "embedder": EMBEDDER, "seed": SEED,
            "per_type": per_type, **base}
    found = [{**row, **head} for row in correctness(index, sample, retrievers, base["code"])]
    path = write_rows(SLUG, f"checks_latency__{index.corpus}", found)
    matched = sum(r["passed"] for r in found)
    print(f"latency correctness: {matched} of {sum(r['n'] for r in found)} answers equal "
          f"the quality rows, {path}", flush=True)
    wrapped, records = recorder(retrievers, sample)
    out = raw_path(SLUG, f"latency__{index.corpus}__{EMBEDDER}")
    print(f"latency {index.corpus}: {len(sample)} questions x {len(wrapped)} methods x "
          f"{rounds} rounds", flush=True)
    rows = latency.measure(out, index, wrapped, sample, rounds, head)
    stages = [{**record, "corpus": index.corpus, "code": base["code"],
               "commit": base["commit"]} for record in records]
    path = write_rows(SLUG, f"stages__{index.corpus}__{EMBEDDER}", stages)
    errors = sum(r["errors"] for r in rows)
    print(f"latency rows: {len(rows)}, {errors} errors; stages: {len(stages)} records, "
          f"{path}", flush=True)
    if errors:
        raise SystemExit(f"{errors} timed queries failed; see {out}")

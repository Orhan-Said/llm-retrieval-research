"""Run the link_rank follow-up on one vault corpus and write its raw rows.

    python -m lrr.next.link_rank.run --corpus vault-S --stages quality
    python -m lrr.next.link_rank.run --corpus vault-S --stages latency --rounds 5 --per-type 15

`quality` runs the six methods of `methods.registry` in one process over the answerable
questions, every method on a question before the next question, and writes one file per
method; then `derive` (also a stage of its own, so it can be run again without the
experiment) writes the sweep rows and the check rows from those files. `latency` times
five of the methods in interleaved rounds (`timing.py`). One corpus per process, as
scripts/run_retrieval.sh does. A trial sets LRR_NEXT_RESULTS (see lrr.next.common) and
passes --limit or --ids, so its rows go to a scratch folder.

Two things are refused in the first second rather than after the pass: rows bound for
the repository's results from uncommitted code (`write_rows` would refuse them only
after every question had run), and a subset of the questions bound there (the summary
would build its decisions from fewer questions without saying so).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping

from lrr import run_retrieval
from lrr.corpus import ROOT, count_tokens, load_questions, questions_sha
from lrr.next.common import REPO_RESULTS, raw_path, refuse_dirty, run_base, write_rows
from lrr.next.link_rank import bonus
from lrr.next.link_rank.methods import expand, registry
from lrr.next.link_rank.ranks import complete_rank, evidence_ranks, two_note_ranks
from lrr.next.link_rank.scores import pair_tokens
from lrr.next.link_rank.settings import (
    DEPTH,
    EMBEDDER,
    FULL_DEPTH,
    LATENCY_ROUNDS,
    PER_TYPE,
    SLUG,
    TOKEN_LIMIT,
    TOP_LINKS,
    K,
)
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_index
from lrr.retrieval.methods import Retrieved, ranked_docs

Retrieve = Callable[..., Retrieved]
STAGES = ("quality", "derive", "latency")


def vault_sha(corpus: str) -> str | None:
    """The `sha256` of a vault's MANIFEST.json: data/vault/L and XL are not tracked by
    git, so a regenerated vault would otherwise change results silently."""
    if not corpus.startswith("vault-"):
        return None
    path = ROOT / "data" / "vault" / corpus.removeprefix("vault-") / "MANIFEST.json"
    return json.loads(path.read_text(encoding="utf-8"))["sha256"]


def rows_name(corpus: str, method: str) -> str:
    return f"{corpus}__{method}__{EMBEDDER}"


def reference_chunks(index: Index, name: str, question: str) -> list[int]:
    """The candidate chunks a reference reranked, which its trace does not keep. Both
    first stages are deterministic, so they are computed again after the call."""
    if name == "graph_expand":
        return list(expand(index, question).chunk_ids)
    if name == "hybrid_rerank":
        return [i for i, _ in methods.fused(index, question, methods.POOL)][:methods.POOL]
    raise ValueError(f"{name}: not a reference method of this follow-up")


def _reranker_inputs(index: Index, name: str, question: str, trace: dict
                     ) -> tuple[dict, list[str]]:
    """The trace without `_inputs` and with `chunks` for a reference, and the texts
    the reranker scored."""
    texts = trace.get("_inputs")
    rest = {key: value for key, value in trace.items() if key != "_inputs"}
    if texts is not None:
        return rest, list(texts)
    ids = reference_chunks(index, name, question)
    if ranked_docs(index, ids) != rest["pool"]:
        raise ValueError(f"{name}: recomputed candidates do not give the pool it reranked")
    return {**rest, "chunks": [index.chunks[i].id for i in ids]}, [
        index.chunks[i].text for i in ids]


def answer(index: Index, name: str, retrieve: Retrieve, question: Mapping,
           base: Mapping) -> dict:
    """One quality row: the published row's fields, scored at depth `DEPTH`, plus the
    full note order, evidence ranks, and what the reranker was shown."""
    text, evidence = question["question"], question["evidence"]
    result = retrieve(index, text, K, FULL_DEPTH)
    trace, texts = _reranker_inputs(index, name, text, result.trace)
    tokens = pair_tokens(text, texts)
    trace = {**trace, "input_sha": hashlib.sha256("\x1f".join(texts).encode()).hexdigest()}
    if "logits" in trace:
        assert index.vault is not None
        pool = set(trace["pool"])
        tops = bonus.top_notes(trace["chunk_docs"], trace["logits"], TOP_LINKS)
        trace = {**trace, "top_links": {t: [n for n in index.vault.notes[t].links
                                            if n in pool] for t in tops}}
    cut = Retrieved(result.docs[:DEPTH], result.contexts, result.seconds, result.usage,
                    trace, result.context_docs)
    found = evidence_ranks(result.docs, evidence)
    prefixes = trace.get("prefixes", {})
    return {"corpus": index.corpus, "method": name, "embedder": index.embedder,
            "id": question["id"], "type": question["type"], "subtype": question["subtype"],
            "docs": cut.docs, "seconds": result.seconds,
            "context_tokens": sum(count_tokens(c) for c in result.contexts),
            **run_retrieval.score(cut, evidence), **run_retrieval.shown(name, cut, evidence),
            **run_retrieval.pool(cut, evidence), "trace": trace,
            "ranked_notes": result.docs, "evidence_ranks": found,
            "complete_rank": complete_rank(found), **two_note_ranks(question, result.docs),
            "prefixed_chunks": sum(1 for d in trace.get("chunk_docs", []) if d in prefixes),
            "reranker_pairs": len(texts), "reranker_tokens": sum(tokens),
            "reranker_truncated": sum(1 for t in tokens if t > TOKEN_LIMIT), **base}


def quality(index: Index, questions: list[dict], factories: Mapping[str, Callable[[], Retrieve]],
            base: Mapping) -> dict[str, list[dict]]:
    """Every method on every answerable question, methods in registry order within a
    question, after one untimed warm-up call per method."""
    answerable = [q for q in questions if q["evidence"]]
    retrievers = {name: make() for name, make in factories.items()}
    for retrieve in retrievers.values():
        retrieve(index, answerable[0]["question"])
    rows: dict[str, list[dict]] = {name: [] for name in retrievers}
    for q in answerable:
        for name, retrieve in retrievers.items():
            rows[name].append(answer(index, name, retrieve, q, base))
    return rows


def pick(questions: list[dict], limit: int | None, ids: list[str] | None) -> list[dict]:
    """The answerable questions of a trial: the named ids, or the first `limit`."""
    answerable = [q for q in questions if q["evidence"]]
    if ids:
        known = {q["id"] for q in answerable}
        unknown = [i for i in ids if i not in known]
        if unknown:
            raise ValueError(f"not answerable question ids: {', '.join(unknown)}")
        return [q for q in answerable if q["id"] in set(ids)]
    return answerable[:limit] if limit else answerable


def versions_of(base: Mapping) -> dict:
    return {"code": base["code"], "commit": base["commit"]}


def provenance(corpus: str) -> dict:
    """The settings every row of a pass carries besides the code version."""
    return {"chunk": list(run_retrieval.CHUNK), "child": list(run_retrieval.CHILD),
            "questions_sha": questions_sha(corpus), "vault_sha": vault_sha(corpus)}


def run_quality(index: Index, questions: list[dict], base: Mapping) -> None:
    """The quality pass, stamped with the base taken as the process started."""
    rows = quality(index, questions, registry(index.corpus), base)
    for name, mine in rows.items():
        path = write_rows(SLUG, rows_name(index.corpus, name), mine)
        mean = sum(r["recall@5"] for r in mine) / len(mine)
        print(f"quality {name}: {len(mine)} rows, recall@5 {mean:.3f}, {path}", flush=True)


def preflight(corpus: str, subset: bool) -> dict:
    """The base of this process, taken before any work: its code is the code every
    stage runs, even if a file in the checkout changes during the pass. Refuses at once
    what `write_rows` would refuse at the end, and a subset bound for the results."""
    base = run_base(**provenance(corpus))
    target = raw_path(SLUG, "preflight")
    refuse_dirty("preflight", [base], target)
    if subset and target.is_relative_to(REPO_RESULTS):
        raise ValueError("--limit and --ids run a subset of the questions, which the "
                         "results folder must not hold; set LRR_NEXT_RESULTS for a trial")
    return base


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, choices=("vault-S", "vault-L", "vault-XL"))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["quality", "latency"])
    parser.add_argument("--limit", type=int, help="quality: the first N answerable questions")
    parser.add_argument("--ids", nargs="+", help="quality: these question ids only")
    parser.add_argument("--rounds", type=int, default=LATENCY_ROUNDS,
                        help="latency: kept rounds")
    parser.add_argument("--per-type", type=int, default=PER_TYPE,
                        help="latency: sampled questions per type")
    args = parser.parse_args(argv)
    # Imported here so that `run` stays importable without the timing module's cost.
    from lrr.next.link_rank.derive import derive
    from lrr.next.link_rank.timing import run_latency

    base = preflight(args.corpus, bool(args.limit or args.ids))
    questions = load_questions(args.corpus)
    needs_index = {"quality", "latency"} & set(args.stages)
    index = build_index(args.corpus, *run_retrieval.CHUNK, EMBEDDER) if needs_index else None
    if index is not None:
        print(f"index {args.corpus}: {len(index.docs)} notes, {len(index.chunks)} chunks",
              flush=True)
    if "quality" in args.stages:
        assert index is not None
        chosen = pick(questions, args.limit, args.ids)
        print(f"quality {args.corpus}: {len(chosen)} questions", flush=True)
        run_quality(index, chosen, base)
    if "quality" in args.stages or "derive" in args.stages:
        derive(args.corpus, questions, base)
    if "latency" in args.stages:
        assert index is not None
        # The time and load are the latency pass's own; the code is the process's.
        run_latency(index, questions, args.rounds, args.per_type,
                    {**run_base(**provenance(args.corpus)), **versions_of(base)})


if __name__ == "__main__":
    main()

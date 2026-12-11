"""Run the retrieval methods of the main study on the real vault.

    LRR_NEXT_RESULTS=/tmp/rv python -m lrr.next.real_vault.run v1-trial --work DIR
    python -m lrr.next.real_vault.run final --work DIR

`v1-trial` runs the nine methods on the v1 questions and writes the top-5 lists that
pooled adjudication reads (work/pool/v1_top5.jsonl); it writes no result rows.
`final` is the only producer of reported rows (see `final.py`). Rows are built as
`lrr.run_retrieval.run` builds them, with the same keys, plus this follow-up's fields;
`run` itself is not called, because it writes into results/raw/retrieval.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np

from lrr.corpus import chunk_documents, count_tokens
from lrr.embed import embed
from lrr.next.real_vault.notes import RealVault, drop_fences, load_real_vault
from lrr.next.real_vault.passage import Span, passage_recall
from lrr.next.real_vault.questions import load_real_questions
from lrr.next.real_vault.settings import (
    BUDGETS,
    CORPUS,
    DOCS_ROOT,
    EMBEDDER,
    INDEX_DIR,
    QUESTIONS_DIR,
    SIM_DRAWS,
    SIMS,
    WORK_DIR,
)
from lrr.retrieval import methods
from lrr.retrieval.index import Index, build_fts
from lrr.retrieval.methods import Retrieved
from lrr.retrieval.provenance import stamp
from lrr.run_retrieval import CHILD, CHUNK, pool, score, shown
from lrr.vault.parse import Vault

Factory = Callable[[], Callable[..., Retrieved]]


def build_index_from(corpus: str, docs: dict[str, str], vault: Vault, size: int, overlap: int,
                     embedder: str, store: Path | None = None) -> Index:
    """An `Index` over given documents and vault, as `build_index` makes one from a
    named corpus. With `store`, the chunk list, vectors and FTS5 file are kept there."""
    if set(vault.notes) != set(docs):
        raise ValueError(f"{corpus}: documents and vault hold different notes "
                         f"({len(set(docs) ^ set(vault.notes))} differ)")
    chunks = chunk_documents(docs, size, overlap)
    empty = sorted(set(docs) - {c.doc for c in chunks})
    if empty:
        raise ValueError(f"{corpus}: notes without a chunk: {', '.join(empty[:5])}")
    vectors = embed([c.text for c in chunks], embedder)
    path = ":memory:"
    if store is not None:
        folder = store / f"{corpus}__{size}_{overlap}"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        np.save(folder / "vectors.npy", vectors)
        (folder / "chunks.jsonl").write_text("".join(
            json.dumps({"id": c.id, "doc": c.doc, "position": c.position, "tokens": c.tokens})
            + "\n" for c in chunks), encoding="utf-8")
        path = str(folder / "fts.sqlite")
    by_doc: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        by_doc.setdefault(chunk.doc, []).append(i)
    return Index(corpus, docs, chunks, vectors, embedder, build_fts(chunks, path), vault, by_doc)


def registry_for(corpus: str, docs: dict[str, str], vault: Vault, embedder: str,
                 condition: str, store: Path | None = None) -> dict[str, Factory]:
    """The nine methods of the main study, or a sweep condition's matched pair with a
    larger link budget and rerank pool."""
    if condition in BUDGETS:
        budget = BUDGETS[condition]
        return {f"graph_expand_b{budget}":
                lambda: methods.make_graph_expand(backlinks=True, budget=budget),
                f"hybrid_rerank_p{budget}": lambda: methods.make_hybrid_rerank(budget)}
    return {
        "bm25": lambda: methods.bm25, "dense": lambda: methods.dense,
        "hybrid": lambda: methods.hybrid, "hybrid_rerank": lambda: methods.hybrid_rerank,
        "hybrid_rerank_p80": lambda: methods.hybrid_rerank_p80,
        "parent_doc": lambda: methods.make_parent_doc(
            build_index_from(corpus, docs, vault, *CHILD, embedder, store)),
        "graph_expand": lambda: methods.make_graph_expand(backlinks=True),
        "graph_expand_outlinks": lambda: methods.make_graph_expand(backlinks=False),
        "graph_ppr": lambda: methods.make_graph_ppr(),
    }


def budget_of(name: str) -> int | None:
    for budget in BUDGETS.values():
        if name.endswith((f"_b{budget}", f"_p{budget}")):
            return budget
    return None


def run_pass(index: Index, name: str, retrieve: Callable[..., Retrieved],
             questions: list[dict], base: dict,
             spans: dict[str, list[list[Span]]] | None = None) -> list[dict]:
    """One pass over the answerable questions, after one untimed warm-up call. The
    row has the keys of a `run_retrieval.run` row, then this follow-up's fields, then
    `base` (settings, code version) and the time and load as the pass starts."""
    answerable = [q for q in questions if q["evidence"]]
    retrieve(index, answerable[0]["question"])
    started = {**base, **stamp()}
    rows = []
    for q in answerable:
        result = retrieve(index, q["question"])
        extra: dict = {"family": q.get("family"), "answer_in_code": q.get("answer_in_code")}
        if spans is not None:
            extra |= passage_recall(result, spans[q["id"]], index.docs)
        if "seeds" in result.trace and "pool" in result.trace:
            extra["pool_beyond_seeds"] = len(set(result.trace["pool"])
                                             - set(result.trace["seeds"]))
        if (budget := budget_of(name)) is not None:
            extra["budget"] = budget
        rows.append({"corpus": index.corpus, "method": name, "embedder": index.embedder,
                     "id": q["id"], "type": q["type"], "subtype": q["subtype"],
                     "docs": result.docs, "seconds": result.seconds,
                     "context_tokens": sum(count_tokens(c) for c in result.contexts),
                     **score(result, q["evidence"]), **shown(name, result, q["evidence"]),
                     **pool(result, q["evidence"]),
                     **({"trace": result.trace} if result.trace else {}), **extra, **started})
    return rows


def condition_vault(condition: str, root: Path = DOCS_ROOT) -> RealVault:
    """The file as is, or with fenced code removed (nocode); one link graph for both."""
    return load_real_vault(root, drop_fences if condition == "nocode" else (lambda t: t))


def pick(questions: list[dict], limit: int | None) -> list[dict]:
    answerable = [q for q in questions if q["evidence"]]
    return answerable[:limit] if limit else answerable


def v1_trial(work: Path, questions_dir: Path, store: Path, limit: int | None,
             only: list[str] | None) -> Path:
    """The nine methods on v1; writes the top-5 lists that pooled adjudication shows."""
    from lrr.next.real_vault.protocol import load_checked
    from lrr.retrieval.provenance import versions

    rv = load_checked()
    questions = pick(load_real_questions("1", questions_dir), limit)
    index = build_index_from(CORPUS, rv.docs, rv.vault, *CHUNK, EMBEDDER, store / "primary")
    print(f"index primary: {len(index.docs)} notes, {len(index.chunks)} chunks", flush=True)
    code = versions()["code"]
    tops = []
    for name, make in registry_for(CORPUS, rv.docs, rv.vault, EMBEDDER, "primary",
                                   store / "primary").items():
        if only and name not in only:
            continue
        rows = run_pass(index, name, make(), questions, {})
        tops += [{"id": r["id"], "method": name, "top5": r["docs"][:5], "code": code}
                 for r in rows]
        mean = sum(r["recall@5"] for r in rows) / len(rows)
        print(f"v1-trial {name}: {len(rows)} questions, recall@5 {mean:.3f}", flush=True)
    path = work / "pool" / "v1_top5.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(t) + "\n" for t in tops), encoding="utf-8")
    print(f"v1-trial: {len(tops)} top-5 lists, {path}", flush=True)
    return path


def main(argv: list[str] | None = None) -> None:
    from lrr.next.real_vault.final import STAGES, run_final

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("v1-trial", "final"))
    parser.add_argument("--work", type=Path, default=WORK_DIR)
    parser.add_argument("--questions-dir", type=Path, default=QUESTIONS_DIR)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR,
                        help="where each condition's chunk list, vectors and FTS5 file go")
    parser.add_argument("--limit", type=int, help="the first N answerable questions (trial)")
    parser.add_argument("--methods", nargs="+", help="only these methods (trial)")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES),
                        help="final: the stages to run")
    parser.add_argument("--sims", type=int, default=SIMS, help="final power: simulated sets")
    parser.add_argument("--draws", type=int, default=SIM_DRAWS,
                        help="final power: bootstrap draws per simulated set")
    parser.add_argument("--corpora", nargs="+", default=None,
                        help="final figures: synthetic vaults to compare (default S, L, XL)")
    args = parser.parse_args(argv)
    if args.command == "v1-trial":
        v1_trial(args.work, args.questions_dir, args.index_dir, args.limit, args.methods)
    else:
        run_final(args)


if __name__ == "__main__":
    main()

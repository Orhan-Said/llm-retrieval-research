"""graph_expand's candidate list, ranked with the link: four new retrieval methods.

All four share graph_expand's first stage exactly (`expand`): the same hybrid seeds, the
same neighbours in the same order, the same 80-chunk cut. Only the scores that order the
list differ, so a comparison with graph_expand isolates the ranking.

- link_context: chunks of a note reached through a link are scored with the linking
  sentence in front (`context.note_prefixes`).
- link_title: the same with the linking note's title only, the control for the title
  of a journal entry naming the author and date an alias question names.
- link_bonus: plain chunks, z-scored logits, plus a bonus for notes the top note links.
- link_both: the link_context inputs, then the bonus on their logits.

The generator still gets plain chunks: contexts come from `chunk_result`. The reranker
texts go into `trace["_inputs"]` as a reference, so the runner can hash and count them
after the clock has stopped; the runner removes them before a row is written.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from lrr import run_retrieval
from lrr.next.link_rank import bonus
from lrr.next.link_rank.context import note_prefixes, reranker_texts
from lrr.next.link_rank.scores import logits
from lrr.next.link_rank.settings import BACKLINKS, BETA, BUDGET, EMBEDDER, SEEDS, TOP
from lrr.retrieval.index import Index
from lrr.retrieval.methods import Retrieved, _seed_docs, _timed, chunk_result, ranked_docs

BONUS_SCALE = "pool z, ddof 0"


@dataclass(frozen=True)
class Expansion:
    seeds: tuple[str, ...]
    linked: tuple[str, ...]  # seeds, then each seed's unlisted neighbours, before the cut
    chunk_ids: tuple[int, ...]  # candidate chunks in pool order, cut at the budget


def expand(index: Index, question: str, seeds: int = SEEDS, budget: int = BUDGET
           ) -> Expansion:
    """The first four statements of `make_graph_expand`'s method."""
    assert index.vault is not None, "link-graph retrieval needs a vault"
    seed_docs = [d for d, _ in _seed_docs(index, question, seeds)]
    notes = list(seed_docs)
    for doc in seed_docs:
        notes += [n for n in index.vault.neighbours(doc, BACKLINKS) if n not in notes]
    candidates = [i for n in notes for i in index.by_doc.get(n, [])][:budget]
    return Expansion(tuple(seed_docs), tuple(notes), tuple(candidates))


def _ms(start: float, end: float) -> float:
    return round((end - start) * 1000, 4)


def _first_stage(index: Index, question: str, seeds: int, budget: int, prefixed: bool,
                 title_only: bool) -> tuple[Expansion, dict, list[str], dict]:
    """The expansion, the trace fields every new method shares (with the `seeds` and
    `context` stage times), the reranker texts, and the prefix fields (empty for plain
    inputs). The stages are timed with perf_counter only, which costs microseconds."""
    t0 = time.perf_counter()
    found = expand(index, question, seeds, budget)
    t1 = time.perf_counter()
    pool = ranked_docs(index, list(found.chunk_ids))
    trace = {"seeds": list(found.seeds), "linked": list(found.linked), "pool": pool,
             "candidates": len(found.chunk_ids),
             "chunks": [index.chunks[i].id for i in found.chunk_ids],
             "chunk_docs": [index.chunks[i].doc for i in found.chunk_ids]}
    extra: dict = {}
    prefixes: dict[str, str] = {}
    if prefixed:
        assert index.vault is not None
        made = note_prefixes(index.vault, pool, found.seeds, title_only)
        prefixes = made.prefixes
        extra = {"prefixes": made.prefixes, "sources": made.sources, "capped": made.capped,
                 "no_sentence": made.no_sentence}
    texts = reranker_texts(index, found.chunk_ids, prefixes)
    ms = {"seeds": _ms(t0, t1), "context": _ms(t1, time.perf_counter())}
    return found, {**trace, "ms": ms}, texts, extra


def _input_kind(prefixed: bool, title_only: bool) -> str:
    return "plain" if not prefixed else "title" if title_only else "context"


def make_link_context(title_only: bool = False, seeds: int = SEEDS,
                      budget: int = BUDGET) -> Callable[..., Retrieved]:
    """link_context, or link_title with `title_only`: logits of the prefixed inputs,
    stable descending."""

    def link_context(index: Index, question: str, k: int, depth: int) -> Retrieved:
        found, trace, texts, extra = _first_stage(index, question, seeds, budget, True,
                                                  title_only)
        t1 = time.perf_counter()
        scores = [float(x) for x in logits(question, texts)]
        t2 = time.perf_counter()
        hits = [found.chunk_ids[p] for p in bonus.descending(scores)]
        t3 = time.perf_counter()
        trace = {**trace, "reranker_input": _input_kind(True, title_only), "logits": scores,
                 **extra, "ms": {**trace["ms"], "rerank": _ms(t1, t2), "order": _ms(t2, t3)},
                 "_inputs": texts}
        return chunk_result(index, hits, k, depth, trace)

    link_context.__name__ = "link_title" if title_only else "link_context"
    return _timed(link_context)


def make_link_bonus(top: int = TOP, beta: float = BETA, context: bool = False,
                    seeds: int = SEEDS, budget: int = BUDGET) -> Callable[..., Retrieved]:
    """link_bonus, or link_both with `context`: z-scored logits plus `beta` for every
    chunk of a note that one of the `top` first notes links to."""

    def link_bonus(index: Index, question: str, k: int, depth: int) -> Retrieved:
        found, trace, texts, extra = _first_stage(index, question, seeds, budget, context,
                                                  False)
        t1 = time.perf_counter()
        scores = [float(x) for x in logits(question, texts)]
        t2 = time.perf_counter()
        assert index.vault is not None
        docs = trace["chunk_docs"]
        links = {n: index.vault.notes[n].links
                 for n in bonus.top_notes(docs, bonus.zscores(scores), top)}
        positions = bonus.order(docs, scores, links, top, beta)
        lifted = bonus.lifted_notes(docs, scores, links, top)
        hits = [found.chunk_ids[p] for p in positions]
        t3 = time.perf_counter()
        trace = {**trace, "reranker_input": _input_kind(context, False), "logits": scores,
                 **extra, "boosted": lifted,
                 "bonus": {"top": top, "beta": beta, "scale": BONUS_SCALE},
                 "ms": {**trace["ms"], "rerank": _ms(t1, t2), "order": _ms(t2, t3)},
                 "_inputs": texts}
        return chunk_result(index, hits, k, depth, trace)

    link_bonus.__name__ = "link_both" if context else "link_bonus"
    return _timed(link_bonus)


def registry(corpus: str) -> dict[str, Callable[[], Callable[..., Retrieved]]]:
    """The six methods of one pass, references first. The references are the unchanged
    entries of `lrr.run_retrieval.registry`."""
    published = run_retrieval.registry(corpus, EMBEDDER)
    return {"hybrid_rerank": published["hybrid_rerank"],
            "graph_expand": published["graph_expand"],
            "link_context": lambda: make_link_context(),
            "link_title": lambda: make_link_context(title_only=True),
            "link_bonus": lambda: make_link_bonus(),
            "link_both": lambda: make_link_bonus(context=True)}

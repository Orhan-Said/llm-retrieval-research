"""The probe: published vector stores asked with every kind of query, per passage variant.

For each passage variant, store and build: build once from that variant's vectors,
then ask every kind under every search setting of the store, so query variants and
mechanism kinds are paired within a build. Recall is against the exact top ten of
each query vector over the indexed rows; question rows also keep the evidence recall
of what was returned and of the exact top ten. Every row keeps its per-query recall,
so the summary can pair, match and split queries without asking again.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lrr.bench.data import BenchData, K, exact_kth
from lrr.bench.harness import FORMAT
from lrr.bench.probe_ann import (
    Split,
    ask_all,
    evidence_scores,
    ids_hash,
    make_split,
    sample_ids,
)
from lrr.corpus import chunk_documents, load_documents, load_questions, questions_sha
from lrr.metrics import recall_at_k
from lrr.next import common
from lrr.next.embed_gap import stores
from lrr.next.embed_gap.kinds import Kind, probe_kinds
from lrr.next.embed_gap.settings import (
    CHUNK,
    EMBEDDER,
    FOREIGN_SEED,
    MUSIQUE_COUNT,
    PROBE_COUNT,
    SEED,
    SLUG,
)
from lrr.next.embed_gap.vectors import embed_cached, passage_vectors

QUESTION_FILE = "vault-S"  # every vault size is asked the questions of one file
PASSAGE_VARIANTS = ("P0", "PH")
SECONDARY_KINDS = ("questions/QI", "held-out")  # the templates test needs these two


def split_hashes(n: int, count: int, seed: int = SEED) -> tuple[str, str]:
    """Hashes of the held-out and in-index samples `make_split` draws."""
    held = sample_ids(n, count, seed)
    return ids_hash(held), ids_hash(sample_ids(n, count, seed + 1, exclude=held))


def ask(store: Any, variant: str, kind: Kind, evidence: Sequence[list], base: dict) -> dict:
    """One pass of one kind under one setting."""
    found, recalls, errors = ask_all(store, variant, kind.data, kind.own)
    row = {**base, "variant": variant, "queries": kind.name,
           "query_variant": kind.query_variant, "perturb": kind.perturb,
           "recall@10": round(float(np.mean(recalls)), 4),
           "queries_with_full_recall": int(sum(r == 1.0 for r in recalls)),
           "n": len(recalls), "errors": errors, "load1": round(os.getloadavg()[0], 2),
           "per_query": [round(float(r), 6) for r in recalls], "per_query_evidence": None}
    if kind.query_variant is not None:
        docs = kind.data.docs
        row = {**row, **evidence_scores(kind.data, found, evidence),
               "per_query_evidence": [
                   recall_at_k([docs[r] for r in rows], evidence[i], K) if evidence[i] else None
                   for i, rows in enumerate(found)]}
    return row


def probe_variant(store: Any, parts: Any, kinds: Sequence[Kind], builds: int,
                  evidence: Sequence[list], base: dict) -> list[dict]:
    """`builds` fresh builds of one store from one passage variant, each asked with
    every kind under every setting. The store's table is dropped after each build."""
    rows: list[dict] = []
    for build in range(builds):
        store.fresh()
        store.drop()
        try:
            store.build(parts.indexed)
            segments = store.info().get("segments")
            made = [ask(store, variant, kind, evidence,
                        {**base, "build": build, "segments": segments})
                    for variant in store.variants for kind in kinds]
            after = store.info()
        finally:
            store.drop()
        plans = after.get("plans", {})
        rows += [{**r, "segments_after": after.get("segments"), "plan": plans.get(r["variant"]),
                  "hnsw": after.get("hnsw")} for r in made]
    return rows


def corpus_data(corpus: str, rule: str, texts: Sequence[str], qi: np.ndarray,
                limit: int | None, write: bool) -> tuple[BenchData, dict[int, int], str, bool]:
    """The chunks of a corpus (the first `limit` in a trial) under one passage variant,
    asked with the QI questions, and the position of each chunk in its note."""
    docs = load_documents(corpus)
    chunks = chunk_documents(docs, *CHUNK)
    chunks = chunks if limit is None else chunks[:limit]
    vectors, name, hit = passage_vectors(docs, chunks, rule, write)
    data = BenchData(corpus, [c.text for c in chunks], [c.doc for c in chunks], vectors,
                     list(texts), qi, exact_kth(vectors, qi))
    return data, {i: c.position for i, c in enumerate(chunks)}, name, hit


def foreign_sample(count: int, write: bool) -> tuple[np.ndarray, list[int]]:
    """MuSiQue chunk vectors asked as foreign passages (published cache file)."""
    docs = load_documents("musique")
    chunks = chunk_documents(docs, *CHUNK)
    vectors = passage_vectors(docs, chunks, "P0", write)[0]
    rows = sample_ids(len(chunks), count, FOREIGN_SEED)
    return vectors[rows], rows


def _base(corpus: str, store: Any, parts: Any, rule: str, cache: tuple[str, bool],
          question_file: str, settings: dict, versions: dict) -> dict:
    """The fields of the published probe row, plus this follow-up's."""
    return {"size": corpus.removeprefix("vault-"), "corpus": corpus, "store": store.name,
            "seed": parts.seed, **versions, "format": FORMAT,
            "questions_sha": questions_sha(question_file),
            "held_out": len(parts.held_out_ids), "held_out_hash": ids_hash(parts.held_out_ids),
            "in_index_hash": ids_hash(parts.in_index_ids),
            "indexed_rows": len(parts.indexed.vectors), "passage_variant": rule,
            "passage_cache": cache[0], "cache_hit": cache[1],
            "table_or_collection": stores.table_or_collection(store), "server": settings}


@dataclass(frozen=True)
class Prepared:
    """One passage variant of one corpus, ready to be built and asked."""

    corpus: str
    rule: str
    parts: Split
    kinds: list[Kind]
    cache: tuple[str, bool]
    positions: dict[int, int]


def prepare(corpus: str, rules: Sequence[str], *, limit: int | None, count: int,
            write: bool, with_mechanism: bool) -> tuple[list[dict], list[Prepared]]:
    """The questions asked of a corpus and its kinds on every passage variant. The
    geometry step calls this too, so both see the same query vectors."""
    question_file = QUESTION_FILE if corpus.startswith("vault-") else corpus
    questions = load_questions(question_file)[:count]
    texts = [q["question"] for q in questions]
    qi = embed_cached(texts, EMBEDDER, True, write)[0]
    q0 = embed_cached(texts, EMBEDDER, False, write)[0]
    foreign, foreign_ids = foreign_sample(count, write) if with_mechanism else (None, [])
    prepared = []
    for rule in rules:
        data, positions, name, hit = corpus_data(corpus, rule, texts, qi, limit, write)
        parts = make_split(data, count, SEED)
        asked = probe_kinds(parts, rule, {"QI": qi, "Q0": q0},
                            foreign if rule == "P0" else None,
                            foreign_ids if rule == "P0" else [], [q["id"] for q in questions])
        if not with_mechanism:
            asked = [k for k in asked if k.name in SECONDARY_KINDS]
        prepared.append(Prepared(corpus, rule, parts, asked, (name, hit), positions))
        print(f"{corpus} {rule}: {len(parts.indexed.vectors)} indexed rows, "
              f"{len(asked)} kinds of {count} queries, cache={'hit' if hit else 'new'}",
              flush=True)
    return questions, prepared


def probe_corpus(corpus: str, makers: Sequence[Any], rules: Sequence[str], builds: int,
                 versions: dict, *, limit: int | None, count: int, write: bool,
                 with_mechanism: bool) -> list[dict]:
    """Every store of `makers` on every passage variant of one corpus."""
    questions, prepared = prepare(corpus, rules, limit=limit, count=count, write=write,
                                  with_mechanism=with_mechanism)
    evidence = [q["evidence"] for q in questions]
    question_file = QUESTION_FILE if corpus.startswith("vault-") else corpus
    rows: list[dict] = []
    for make in makers:
        store = make()
        try:
            settings = stores.server_settings(store)
            for one in prepared:
                base = _base(corpus, store, one.parts, one.rule, one.cache, question_file,
                             settings, versions)
                made = probe_variant(store, one.parts, one.kinds, builds, evidence, base)
                print(f"  {store.name} {one.rule}: {len(made)} rows, "
                      f"{sum(r['errors'] for r in made)} errors", flush=True)
                rows += made
        finally:
            stores.close(store)
    return rows


def main_stores(with_m32: bool) -> list[Any]:
    """The published store configurations, under gap_ names, made one at a time."""
    makers: list[Any] = [lambda: stores.GapPgvector(indexed=True)]
    if with_m32:
        makers.append(lambda: stores.GapPgvector(indexed=True, m=32, ef_construction=200))
    return [*makers, lambda: stores.GapQdrant(forced=True),
            lambda: stores.GapQdrant(forced=True, segments=1)]


def run_probe(size: str, builds: int, versions: dict, *, with_m32: bool = False,
              limit: int | None = None, count: int = PROBE_COUNT, write: bool = False,
              allow_extra_services: bool = False, secondary: bool = True) -> dict[str, int]:
    """The main probe at `size`, then the templates probe on vault-L and MuSiQue. The
    published tables and collections are counted before and after, and a change stops
    the run before any row is written, so no raw file holds rows the summary could read
    as valid."""
    services = stores.running_services()
    print(f"running services: {', '.join(services)}", flush=True)
    if not allow_extra_services:
        stores.check_services(services)
    before = stores.snapshot()
    corpus = f"vault-{size}"
    made = {corpus: probe_corpus(corpus, main_stores(with_m32), PASSAGE_VARIANTS, builds,
                                 versions, limit=limit, count=count, write=write,
                                 with_mechanism=True)}
    if secondary:
        for other, other_count in (("vault-L", count), ("musique", min(count, MUSIQUE_COUNT))):
            made[other] = probe_corpus(other, [lambda: stores.GapPgvector(indexed=True)],
                                       ("P0",), builds, versions, limit=limit,
                                       count=other_count, write=write, with_mechanism=False)
    after = stores.snapshot()
    changes = stores.snapshot_changes(before, after)
    published = [name for name in before if name in stores.PUBLISHED_RELATIONS]
    print(f"published tables and collections checked: {len(published)}, changed: "
          f"{len(changes)}", flush=True)
    for note in stores.other_changes(before, after):
        print(f"  changed by another session (not a failure): {note}", flush=True)
    if changes:
        raise RuntimeError("tables or collections the probe did not create changed; no "
                           "probe rows were written: " + "; ".join(changes))
    for name, rows in made.items():
        common.write_rows(SLUG, f"probe__{name}", [{**r, "services": services} for r in rows])
    return {name: len(rows) for name, rows in made.items()}

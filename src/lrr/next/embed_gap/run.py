"""Command line of the embed_gap follow-up.

    python -m lrr.next.embed_gap.run checks --sizes S L XL --write-cache
    python -m lrr.next.embed_gap.run cost --size XL
    python -m lrr.next.embed_gap.run retrieval --sizes S L XL
    python -m lrr.next.embed_gap.run probe --size XL --builds 5
    python -m lrr.next.embed_gap.run geometry --size XL
    python -m lrr.next.embed_gap.summary

The code version is taken once per invocation and each step writes its own raw
files, so a step can be run again alone. The summary refuses rows of two code
versions, and the version covers uncommitted files under src/, so `all` in one
invocation is the way to give every step one version. Without --write-cache nothing
is written under data/: vectors missing from the embedding cache are computed and
kept in memory only. A trial run sets LRR_NEXT_RESULTS and the --limit, --rows,
--count, --builds, --sample and --rounds options. Any failed check or error exits
non-zero. Rows for the repository's results folder must come from committed code, and
`common.write_rows` refuses dirty code only when a step writes, which for the probe is
after hours of work; so a dirty tree is refused here, before the first step.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np

from lrr import embed as embed_module
from lrr.bench.probe_ann import sample_ids
from lrr.corpus import chunk_documents, load_documents
from lrr.next import common
from lrr.next.embed_gap import checks, cost, geometry, probe, retrieve
from lrr.next.embed_gap.settings import (
    BUILDS,
    CELLS,
    CHUNK,
    COST_ROUNDS,
    COST_SAMPLE,
    COST_SEED,
    EMBEDDER,
    MUSIQUE_COUNT,
    PASSAGE_MODEL,
    PROBE_COUNT,
    SIZES,
    SLUG,
)
from lrr.next.embed_gap.vectors import cache_file, embed_cached, passage_texts, wordpiece_counter

STEPS = ("checks", "cost", "retrieval", "probe", "geometry")


def code_version() -> dict:
    """commit and code, taken once as a step starts."""
    base = common.run_base()
    return {"commit": base["commit"], "code": base["code"]}


def refuse_dirty_start(versions: dict) -> None:
    """Stop before any work when uncommitted code would write into results/."""
    target = common.RAW_NEXT.resolve()
    if "+dirty" in versions["code"] and target.is_relative_to(common.REPO_RESULTS.resolve()):
        raise SystemExit(f"code {versions['code']} has uncommitted changes and rows would go "
                         f"to {target}; commit first, or set {common.RESULTS_ENV} to a "
                         "scratch folder for a trial run")


def failed_checks(rows: Sequence[dict]) -> list[dict]:
    """Enforced checks that failed. `passed` None means not checked (a variant with no
    cache file from before the run), which is not a failure."""
    return [r for r in rows if r["passed"] is False and r.get("enforced", True)]


def run_checks(args: argparse.Namespace, versions: dict) -> None:
    rows = [{**row, **versions} for row in checks.all_checks(args.sizes, args.write_cache)]
    common.write_rows(SLUG, "checks", rows)
    failed = failed_checks(rows)
    print(f"checks: {len(rows)} rows, {len(failed)} failed", flush=True)
    if failed:
        raise SystemExit("failed checks: " + "; ".join(
            f"{r['check']} {r['corpus']} {r['variant']}" for r in failed))


def run_cost(args: argparse.Namespace, versions: dict) -> None:
    corpus = f"vault-{args.size}"
    docs = load_documents(corpus)
    chunks = chunk_documents(docs, *CHUNK)
    picked = sample_ids(len(chunks), min(args.sample, len(chunks)), COST_SEED)
    full, texts = cost.texts_for(docs, chunks, picked, passage_texts)
    reference = cost.references(full, picked, _cached)
    print("cost references from the cache: " + ", ".join(
        f"{rule} {'yes' if found is not None else 'no'}" for rule, found in reference.items()),
        flush=True)
    counter = wordpiece_counter(EMBEDDER)
    model = embed_module._model(EMBEDDER)
    mps = embed_module.device() == "mps"

    def sync() -> None:
        if mps:
            import torch
            torch.mps.synchronize()

    rows = cost.cost_rows(
        texts, reference, args.rounds,
        {**versions, "size": args.size, "full_texts": len(chunks), "seed": COST_SEED},
        encode=lambda batch: embed_module.embed(list(batch), EMBEDDER, cache=False),
        tokenize=lambda batch: model.tokenize(list(batch)),
        wordpieces=lambda batch: sum(counter(batch)), sync=sync,
        device=embed_module.device())
    common.write_rows(SLUG, f"cost__{corpus}", rows)
    failed = [r for r in rows if r["error"]]
    print(f"cost: {len(rows)} rows, {len(failed)} failed rounds", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} cost rounds failed: {failed[0]['error']}")


def _cached(texts: Sequence[str], rule: str) -> np.ndarray | None:
    """The cached vectors of a passage variant, or None when no file was there."""
    if not cache_file(texts, PASSAGE_MODEL[rule], False).exists():
        return None
    return embed_cached(texts, PASSAGE_MODEL[rule], False, False)[0]


def run_retrieval(args: argparse.Namespace, versions: dict) -> None:
    chosen = [c for c in CELLS if not args.cells or c.name in args.cells]
    for size in args.sizes:
        rows = retrieve.run_size(size, chosen, versions, args.limit, args.write_cache)
        for method in ("dense", "hybrid_rerank", "graph_expand"):
            today = [r for r in rows if r["cell"] == "QI-P0" and r["method"] == method]
            if today:
                found = retrieve.reproduce(size, method, today)
                print(f"  reproduction vault-{size} {method}: {found['equal']} of "
                      f"{found['compared']} equal, {found['only_published']} not asked",
                      flush=True)


def run_probe(args: argparse.Namespace, versions: dict) -> None:
    written = probe.run_probe(args.size, args.builds, versions, with_m32=args.with_m32,
                              limit=args.rows, count=args.count, write=args.write_cache,
                              allow_extra_services=args.allow_extra_services,
                              secondary=not args.no_secondary)
    print(f"probe rows: {written}", flush=True)


def run_geometry(args: argparse.Namespace, versions: dict) -> None:
    plan = [(f"vault-{args.size}", ("P0", "PH"), True, args.count)]
    if not args.no_secondary:
        plan += [("vault-L", ("P0",), False, args.count),
                 ("musique", ("P0",), False, min(args.count, MUSIQUE_COUNT))]
    for corpus, rules, mechanism, count in plan:
        _, prepared = probe.prepare(corpus, rules, limit=args.rows, count=count,
                                    write=args.write_cache, with_mechanism=mechanism)
        rows = [{**row, **versions} for one in prepared
                for row in geometry.geometry_rows(one.parts.indexed.vectors, one.kinds,
                                                  one.rule, corpus, one.positions)]
        common.write_rows(SLUG, f"geometry__{corpus}", rows)
        kinds = sum(1 for r in rows if r.get("kind_row"))
        print(f"geometry {corpus}: {len(rows) - kinds} query rows, {kinds} kind rows",
              flush=True)


RUNNERS = {"checks": run_checks, "cost": run_cost, "retrieval": run_retrieval,
           "probe": run_probe, "geometry": run_geometry}


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    out.add_argument("step", choices=[*STEPS, "all"])
    out.add_argument("--sizes", nargs="+", default=list(SIZES), choices=SIZES)
    out.add_argument("--size", default="XL", choices=SIZES,
                     help="the size of the probe, the geometry and the cost step")
    out.add_argument("--cells", nargs="*", help="retrieval cells to run (default: all)")
    out.add_argument("--limit", type=int, default=None,
                     help="trial: the first answerable questions of the retrieval step")
    out.add_argument("--rows", type=int, default=None,
                     help="trial: the first chunk rows of each corpus in probe and geometry")
    out.add_argument("--count", type=int, default=PROBE_COUNT,
                     help="queries per kind in the probe and the geometry")
    out.add_argument("--builds", type=int, default=BUILDS)
    out.add_argument("--with-m32", action="store_true", help="add the denser pgvector graph")
    out.add_argument("--no-secondary", action="store_true",
                     help="skip the vault-L and MuSiQue templates probe and geometry")
    out.add_argument("--sample", type=int, default=COST_SAMPLE)
    out.add_argument("--rounds", type=int, default=COST_ROUNDS)
    out.add_argument("--write-cache", action="store_true",
                     help="write new vectors to data/cache/embeddings (git-ignored)")
    out.add_argument("--allow-extra-services", action="store_true",
                     help="trial only: probe although other services run (recorded in rows)")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    # One code version for every step of the invocation: the digest covers uncommitted
    # files under src/, which other work on the machine may change between two invocations.
    versions = code_version()
    print(f"code {versions['code']} commit {versions['commit']}", flush=True)
    refuse_dirty_start(versions)
    for step in STEPS if args.step == "all" else (args.step,):
        print(f"== {step}", flush=True)
        RUNNERS[step](args, versions)


if __name__ == "__main__":
    main()

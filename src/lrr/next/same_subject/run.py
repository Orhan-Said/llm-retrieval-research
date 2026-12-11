"""Run the same_subject follow-up: re-run the published vaults, then build, prove,
index and run each variant. Every corpus is its own step and writes its own files, so
steps can run in any order, be repeated, or be left out.

    python -m lrr.next.same_subject.run --only vault-S vault-L vault-XL
    python -m lrr.next.same_subject.run --only vault-mention-text-XL
    python -m lrr.next.same_subject.run --stage primary

A variant runs only after the bm25 re-run of the vault it is compared with reproduced
its published rows at the same code. A variant with a failed proof check gets its
proof rows and no retrieval rows, and the run exits non-zero. A trial sets
LRR_NEXT_RESULTS, passes --dev, --vault-root (a scratch folder), --no-cache and
--limit or --ids, and runs the trial size only.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from lrr.corpus import load_questions, questions_sha
from lrr.next.common import read_rows, run_base, write_rows
from lrr.next.same_subject import build, plan
from lrr.next.same_subject.dfrows import project_rows, word_rows
from lrr.next.same_subject.index import timed_index, variant_registry
from lrr.next.same_subject.passes import reproduce, rows_for
from lrr.next.same_subject.proof import prove
from lrr.next.same_subject.settings import (
    BASE,
    BY_LABEL,
    CHILD,
    CHUNK,
    EMBEDDER,
    METHODS,
    PUBLISHED_CORPORA,
    SLUG,
    VARIANTS,
    Variant,
    density_label,
)

STAGES = {"published": PUBLISHED_CORPORA,
          **{stage: tuple(v.label for v in VARIANTS if v.stage == stage)
             for stage in ("primary", "sweep", "trial")}}
GATE = "bm25"  # must reproduce its published rows before any variant is run


def pick(questions: list[dict], limit: int | None, ids: Sequence[str] | None) -> list[dict]:
    """The answerable questions of a pass: the named ids, or the first `limit`."""
    answerable = [q for q in questions if q["evidence"]]
    if ids:
        unknown = sorted(set(ids) - {q["id"] for q in answerable})
        if unknown:
            raise ValueError(f"not answerable question ids: {', '.join(unknown)}")
        return [q for q in answerable if q["id"] in set(ids)]
    return answerable[:limit] if limit else answerable


def stamped(rows: list[dict], versions: dict) -> list[dict]:
    return [{**r, **versions} for r in rows]


def with_pass(base: dict) -> dict:
    """The code version, and when the pass ran under what load: rows that describe a
    pass (proof, index build) carry all four, so a timing can be read in its context."""
    return {k: base[k] for k in ("code", "commit", "at", "load1")}


def index_rows(corpus: str, steps: list[dict], base: dict) -> list[dict]:
    return [{"corpus": corpus, "embedder": EMBEDDER, **s, "bytes": None, **base}
            for s in steps]


def run_methods(corpus: str, root: Path, names: Sequence[str], questions: list[dict],
                base: dict, cache: bool, counts: dict[str, int] | None = None
                ) -> tuple[dict[str, list[dict]], int, list[dict]]:
    """Index the folder and run each method; rows by method, chunk count, build steps.
    `counts` are the planned mentions of a variant, for the df rows."""
    index, steps = timed_index(corpus, root, *CHUNK, EMBEDDER, cache)
    print(f"index {corpus}: {len(index.docs)} notes, {len(index.chunks)} chunks", flush=True)
    registry = variant_registry(corpus, root, EMBEDDER, cache, steps)
    out = {}
    for name in names:
        rows = rows_for(index, name, registry[name](), questions, base)
        write_rows(SLUG, f"retrieval/{corpus}__{name}__{EMBEDDER}", rows)
        mean = sum(r["recall@5"] for r in rows) / len(rows)
        print(f"run {corpus} {name}: {len(rows)} rows, recall@5 {mean:.3f}", flush=True)
        out[name] = rows
    df = plan.project_df(build.S_ROOT)
    df_rows = project_rows(corpus, index.chunks, df, counts) + word_rows(corpus, index.chunks)
    versions = {k: base[k] for k in ("code", "commit")}
    write_rows(SLUG, f"df/{corpus}", stamped(df_rows, versions))
    write_rows(SLUG, f"index/{corpus}", index_rows(corpus, steps, with_pass(base)))
    return out, len(index.chunks), steps


def run_published(corpus: str, questions: list[dict], base: dict, cache: bool) -> None:
    root = build.PUBLISHED_VAULTS / corpus.removeprefix("vault-")
    rows, _, _ = run_methods(corpus, root, METHODS, questions, base, cache)
    versions = {k: base[k] for k in ("code", "commit")}
    reps = [reproduce(corpus, name, mine) | versions for name, mine in rows.items()]
    write_rows(SLUG, f"reproduce/{corpus}", reps)
    for rep in reps:
        print(f"reproduce {corpus} {rep['method']}: {rep['equal']} of {rep['compared']} "
              f"equal, reproduces {rep['reproduces']}", flush=True)
    gate = next(r for r in reps if r["method"] == GATE)
    if not gate["reproduces"]:
        raise SystemExit(f"{corpus}: bm25 does not reproduce its published rows "
                         f"({gate['differing']}); no variant may run")


def gate_passed(variant: Variant, code: str, questions: int, dev: bool) -> None:
    """The bm25 re-run of the variant's base vault reproduced, at this code, on the
    questions of this pass; a re-run limited to some questions counts only in a trial."""
    base = BASE[variant.size]
    rows = [r for r in read_rows(SLUG, f"reproduce/{base}") if r["method"] == GATE]
    first = f"{variant.label}: run --only {base} first at this code"
    if not rows or rows[0]["code"] != code or not rows[0]["reproduces"]:
        raise SystemExit(f"{first}; its bm25 re-run must reproduce the published rows")
    ran = rows[0]["questions"]
    if rows[0]["limited"] and not dev:
        raise SystemExit(f"{first}: its bm25 re-run ran {ran} questions, not all")
    if ran != questions:
        raise SystemExit(f"{first}: its bm25 re-run ran {ran} questions, this pass runs "
                         f"{questions}")


def run_variant(variant: Variant, questions: list[dict], base: dict, vault_root: Path,
                cache: bool, dev: bool) -> None:
    gate_passed(variant, base["code"], len(questions), dev)
    versions = {k: base[k] for k in ("code", "commit")}
    df = plan.project_df(build.S_ROOT)
    built, manifest, wrote = build.ensure(variant, vault_root, df)
    folder = build.vault_dir(variant.label, vault_root)
    print(f"build {variant.label}: {manifest['notes']} notes, {manifest['mentions']} "
          f"mentions, {'written' if wrote else 'unchanged'}", flush=True)
    published = build.PUBLISHED_VAULTS / variant.size
    proof = prove(built, folder, published if variant.size in ("L", "XL") else None)
    write_rows(SLUG, f"proof/{variant.label}", stamped(proof, with_pass(base)))
    failed = [r["check"] for r in proof if not r["passed"]]
    print(f"proof {variant.label}: {len(proof) - len(failed)} of {len(proof)} checks "
          "passed", flush=True)
    if failed:
        raise SystemExit(f"{variant.label}: proof checks failed: {', '.join(failed)}")
    write_rows(SLUG, f"mentions/{variant.label}", [
        {"label": variant.label, "title": t, "project": p, "type": built.position_types[t],
         "template": built.templates[t], **versions} for t, p in sorted(built.mentions.items())])
    own = {"family": variant.family, "carriers": variant.carriers, "mode": variant.mode,
           "size": variant.size, "density": density_label(variant.density),
           "seed": variant.seed, "vault_sha256": manifest["sha256"]}
    _, chunks, steps = run_methods(variant.label, folder, variant.methods, questions,
                                   {**base, **own}, cache, built.counts)
    child = next((s["items"] for s in steps if s["step"] == "chunk_small"), None)
    vault = {k: v for k, v in manifest.items() if k != "planned"}
    write_rows(SLUG, f"vaults/{variant.label}", [{**vault, "chunks": chunks,
                                                  "child_chunks": child, **base}])


def corpora(args: argparse.Namespace) -> list[str]:
    labels = [*(args.only or []), *(label for s in args.stage or [] for label in STAGES[s])]
    return list(dict.fromkeys(labels))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=[*PUBLISHED_CORPORA, *BY_LABEL])
    parser.add_argument("--stage", nargs="+", choices=sorted(STAGES))
    parser.add_argument("--limit", type=int, help="the first N answerable questions")
    parser.add_argument("--ids", nargs="+", help="these question ids only")
    parser.add_argument("--vault-root", type=Path, default=build.VAULTS)
    parser.add_argument("--no-cache", action="store_true",
                        help="neither read nor write the embedding cache (a trial)")
    parser.add_argument("--dev", action="store_true",
                        help="allow uncommitted code; rows say +dirty and the summary "
                             "refuses them without --dev")
    args = parser.parse_args(argv)
    labels = corpora(args)
    if not labels:
        parser.error("name corpora with --only or --stage")
    questions = pick(load_questions("vault-S"), args.limit, args.ids)
    base = run_base(chunk=list(CHUNK), child=list(CHILD), questions_sha=questions_sha("vault-S"))
    if "+dirty" in base["code"] and not args.dev:
        raise SystemExit(f"code {base['code']}: the tree has uncommitted changes under src; "
                         "commit first, or pass --dev for a trial")
    print(f"pass: {len(labels)} corpora, {len(questions)} questions, code {base['code']}",
          flush=True)
    for label in labels:
        if label in PUBLISHED_CORPORA:
            run_published(label, questions, base, not args.no_cache)
        else:
            run_variant(BY_LABEL[label], questions, base, args.vault_root, not args.no_cache,
                        args.dev)


if __name__ == "__main__":
    main()

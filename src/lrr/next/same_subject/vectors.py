"""Check that the fresh passage vectors of unchanged chunks equal the cached ones.

    python -m lrr.next.same_subject.vectors
    LRR_NEXT_RESULTS=<scratch folder> python -m lrr.next.same_subject.vectors --dev
    python -m lrr.next.same_subject.vectors --table

Every contrast of this follow-up pairs a published vault, whose passage vectors came
from the embedding cache, with a grown variant embedded afresh. `lrr.embed.embed`
caches passage vectors on disk under a hash of the whole text list, so the vectors of
every corpus are there. This rebuilds each corpus's text list with the package's own
reading and chunking (`index.timed_index` reads with `plan.read_notes` and chunks with
`chunk_documents`), names the cache file as `embed` names it, and holds chunks against
cached vectors of the same note, position and text. It does so at two levels: "chunk"
(CHUNK, the index of every method) and "child" (CHILD, the child index of parent_doc;
the sweep variants were run without parent_doc, so they have no child row).

Each row (one per corpus and level) makes two comparisons:
- Against vault-S, the reference, chunk by chunk. "identical": every vault-S chunk is
  in the corpus with its text unchanged and every vector is bit-identical;
  "within_tolerance": the same, but some vectors differ by at most TOLERANCE;
  "partial": no gap over TOLERANCE, but not every vault-S chunk was compared (a note
  is missing or its text changed); "differs": a gap over TOLERANCE. The other statuses
  say what could not be compared, and "vault_changed" that the folder on disk is not
  the one its vaults row describes.
- Against the published vault a variant's contrasts use (vault-L or vault-XL): every
  chunk the two share by note, position and text (the base_ columns).
After writing, the command exits non-zero if any row fails either comparison.

What this proves and what it does not:
- Agreement only for chunks whose note, position and text are unchanged. Chunks whose
  text changed, and the new chunks, have no cached vector of the same text to meet.
- It re-embeds nothing. It holds the vectors embedded during the same_subject runs
  against those cached before them on this same machine (the published vaults' files
  were written on 2026-12-09 between 06:53 and 09:15 +0400; cache_mtime gives each
  file's time and cache_sha256 its bytes). It says nothing about the model, revision
  or device today, nor about vectors made on another machine.
- The same text need not give the same bits. At CHUNK every compared vector was
  bit-identical in the run of 2026-12-10, but at CHILD a vector depends at round-off
  level (up to about 2.4e-7 per component) on the other texts it was encoded with,
  between any two encodings, cached or fresh: the published vault-L and vault-S child
  files already disagree so. Hence TOLERANCE, a few float32 epsilons. Agreement within
  it does not promise that two passages tied to the seventh decimal keep their order.
- min_cosine is 0.9999999999999998, not 1.0, even for byte-identical rows (float64
  rounding of the float32 norms). The evidence is identical == compared and
  max_abs_diff, not the cosine.

One row per corpus and level goes to results/raw/next/same_subject/vectors.jsonl and
the table to results/summary/next_same_subject__vectors.csv. `summary.load` reads only
the kinds in `summary.KINDS`, so this file never meets its one-code check.
`summary.main` replaces the tables it writes and leaves this one (`summary.KEPT`);
`--table` writes it again from the raw file if it is ever lost. As in `run.py`,
uncommitted code is refused unless `--dev`, and a trial must write to
LRR_NEXT_RESULTS; the vaults rows are read from the repository either way.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from lrr import embed as embed_module
from lrr.corpus import Chunk, chunk_documents
from lrr.next import common
from lrr.next.common import REPO_RESULTS, read_rows, run_base, write_rows, write_table
from lrr.next.same_subject import build
from lrr.next.same_subject.plan import read_notes
from lrr.next.same_subject.settings import (
    BASE,
    BY_LABEL,
    CHILD,
    CHUNK,
    EMBEDDER,
    PUBLISHED_CORPORA,
    SLUG,
)
from lrr.store import read_rows as read_jsonl

REFERENCE = "vault-S"
RAW_NAME = "vectors"  # not under any folder `summary.load` reads
TABLE = "vectors"
LEVELS = {"chunk": CHUNK, "child": CHILD}
TOLERANCE = 1e-6  # the largest component gap still counted as agreement
BLOCK = 4096  # rows compared at once, to bound memory on the 130,176-row child files
OK = frozenset({"reference", "identical", "within_tolerance"})
BASE_OK = frozenset({None, "identical", "within_tolerance"})
VAULT_ROWS = REPO_RESULTS / "raw" / "next" / SLUG
PUBLISHED = {label: build.PUBLISHED_VAULTS / label.removeprefix("vault-")
             for label in PUBLISHED_CORPORA}
MEASURED = ("chunks", "cache_file", "cache_sha256", "cache_bytes", "cache_mtime",
            "reference_chunks", "small_chunks", "compared", "identical", "max_abs_diff",
            "min_cosine", "reference_file", "reference_sha256", "base", "base_status",
            "base_compared", "base_identical", "base_max_abs_diff", "base_file",
            "base_sha256")
TABLE_COLUMNS = ("corpus", "level", "status", "fresh", "chunks", "reference_chunks",
                 "small_chunks", "compared", "identical", "max_abs_diff", "min_cosine",
                 "base", "base_status", "base_compared", "base_identical",
                 "base_max_abs_diff", "tolerance", "cache_file", "cache_sha256",
                 "cache_mtime", "reference_sha256", "base_sha256", "vault_sha256",
                 "vault_sha256_ok", "embedder", "code", "commit")
ORDER = {label: i for i, label in enumerate(BY_LABEL)}


class Corpus(NamedTuple):
    label: str
    root: Path
    fresh: bool  # embedded afresh by this follow-up (a grown variant)
    sha256: str | None  # the vault's digest from its vaults row


class Loaded(NamedTuple):
    chunks: list[Chunk]
    vecs: np.ndarray
    path: Path
    sha256: str


def cache_path(texts: Sequence[str], name: str = EMBEDDER) -> Path:
    """The file `lrr.embed.embed(texts, name)` reads and writes for passages."""
    key = hashlib.sha256(
        ("\x1f".join([name, embed_module.EMBEDDERS[name][1], "", *texts])).encode()
    ).hexdigest()[:24]
    return embed_module.CACHE / f"{name}-{key}.npy"


def chunks_of(root: Path, split: tuple[int, int] = CHUNK) -> list[Chunk]:
    """The chunks `index.timed_index` embeds for the vault at `root`, in its order."""
    return chunk_documents(read_notes(root), *split)


def levels_of(label: str) -> tuple[str, ...]:
    """A child index exists for the published vaults and the variants run with
    parent_doc; the sweep variants were run without it."""
    variant = BY_LABEL.get(label)
    if variant is None or "parent_doc" in variant.methods:
        return ("chunk", "child")
    return ("chunk",)


def base_of(label: str) -> str | None:
    """The published vault a variant's contrasts use, unless it is the reference."""
    variant = BY_LABEL.get(label)
    base = BASE[variant.size] if variant is not None else None
    return None if base == REFERENCE else base


def compare(chunks: Sequence[Chunk], vecs: np.ndarray, ref_chunks: Sequence[Chunk],
            ref_vecs: np.ndarray, block: int = BLOCK) -> dict:
    """Hold each chunk of a reference note against the reference vector of the same
    note and position, when its text is the same. Matching by note and position, not
    by text alone, keeps duplicate texts apart."""
    ref = {(c.doc, c.position): (i, c.text) for i, c in enumerate(ref_chunks)}
    ref_docs = {c.doc for c in ref_chunks}
    small = [i for i, c in enumerate(chunks) if c.doc in ref_docs]
    pairs = [(i, ref[key][0]) for i in small
             if (key := (chunks[i].doc, chunks[i].position)) in ref
             and ref[key][1] == chunks[i].text]
    if not pairs:
        return {"small_chunks": len(small), "compared": 0, "identical": 0,
                "max_abs_diff": None, "min_cosine": None}
    same, gaps, cosines = 0, [], []
    for start in range(0, len(pairs), block):
        part = pairs[start:start + block]
        mine = np.asarray(vecs[[i for i, _ in part]])
        theirs = np.asarray(ref_vecs[[j for _, j in part]])
        same += sum(a.tobytes() == b.tobytes() for a, b in zip(mine, theirs, strict=True))
        a, b = mine.astype(np.float64), theirs.astype(np.float64)
        gaps.append(float(np.abs(a - b).max()))
        norms = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cosines.append(float(((a * b).sum(axis=1) / norms).min()))
    return {"small_chunks": len(small), "compared": len(pairs), "identical": int(same),
            "max_abs_diff": max(gaps), "min_cosine": min(cosines)}


def status_of(found: Mapping, reference_chunks: int | None = None) -> str:
    """The verdict of one comparison. With `reference_chunks` every reference chunk
    must have been compared; a base comparison needs no such coverage."""
    if not found["compared"]:
        return "nothing_compared"
    if not found["max_abs_diff"] <= TOLERANCE:  # a NaN differs too
        return "differs"
    if reference_chunks is not None and not (
            found["compared"] == found["small_chunks"] == reference_chunks):
        return "partial"
    return "identical" if found["identical"] == found["compared"] else "within_tolerance"


def file_facts(path: Path) -> dict:
    """What identifies the bytes compared: the cache name hashes texts, not vectors."""
    stat = path.stat()
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"cache_sha256": digest, "cache_bytes": stat.st_size,
            "cache_mtime": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat()}


def _against_base(mine: Loaded, label: str | None, base: Loaded | None) -> dict:
    if label is None:
        return {}
    if base is None:
        return {"base": label, "base_status": "missing_base"}
    out = {"base": label, "base_file": base.path.name, "base_sha256": base.sha256}
    if base.path == mine.path:
        return out | {"base_status": "same_file"}
    found = compare(mine.chunks, mine.vecs, base.chunks, base.vecs)
    return out | {"base_status": status_of(found), "base_compared": found["compared"],
                  "base_identical": found["identical"],
                  "base_max_abs_diff": found["max_abs_diff"]}


def _measure(corpus: Corpus, level: str, notes: dict[str, str] | None,
             loaded: dict[tuple[str, str], Loaded]) -> tuple[str, dict]:
    """The status and measures of one corpus at one level. The reference and the
    published vaults are kept in `loaded` for the corpora after them."""
    if notes is None:
        return "missing_vault", {}
    chunks = chunk_documents(notes, *LEVELS[level])
    path = cache_path([c.text for c in chunks])
    found: dict = {"chunks": len(chunks), "cache_file": path.name}
    if not path.exists():
        return "missing_cache", found
    vecs = np.load(path, mmap_mode="r")
    found |= file_facts(path)
    ref = loaded.get((REFERENCE, level))
    if vecs.ndim != 2 or vecs.shape[0] != len(chunks) or (
            ref is not None and vecs.shape[1] != ref.vecs.shape[1]):
        return "bad_shape", found
    mine = Loaded(chunks, vecs, path, found["cache_sha256"])
    if corpus.label == REFERENCE:
        loaded[(REFERENCE, level)] = mine
        return "reference", found | {"reference_chunks": len(chunks)}
    if not corpus.fresh:
        loaded[(corpus.label, level)] = mine
    base = base_of(corpus.label)
    found |= _against_base(mine, base, loaded.get((base, level)) if base else None)
    if ref is None:
        return "missing_reference", found
    found |= {"reference_chunks": len(ref.chunks), "reference_file": ref.path.name,
              "reference_sha256": ref.sha256}
    if path == ref.path:
        return "same_file", found
    found |= compare(chunks, vecs, ref.chunks, ref.vecs)
    return status_of(found, len(ref.chunks)), found


def check(corpora: Sequence[Corpus], stamp: dict) -> list[dict]:
    """One row per corpus and level. vault-S, the reference, must come first, and the
    published vaults before the variants held against them."""
    if not corpora or corpora[0].label != REFERENCE:
        raise ValueError(f"name {REFERENCE} first: it is the reference")
    loaded: dict[tuple[str, str], Loaded] = {}
    rows = []
    for corpus in corpora:
        notes = read_notes(corpus.root) if corpus.root.is_dir() else None
        vault_ok = None if notes is None or corpus.sha256 is None else (
            build.digest(build.read_files(corpus.root)) == corpus.sha256)
        for level in levels_of(corpus.label):
            status, found = _measure(corpus, level, notes, loaded)
            row = {"corpus": corpus.label, "level": level, "split": list(LEVELS[level]),
                   "status": "vault_changed" if vault_ok is False else status,
                   "fresh": corpus.fresh, **dict.fromkeys(MEASURED), **found,
                   "tolerance": TOLERANCE, "vault_sha256": corpus.sha256,
                   "vault_sha256_ok": vault_ok, "embedder": EMBEDDER, **stamp}
            print(f"{corpus.label} {level}: {row['status']}, chunks {row['chunks']}, "
                  f"compared {row['compared']}, identical {row['identical']}, "
                  f"max_abs_diff {row['max_abs_diff']}; base {row['base']} "
                  f"{row['base_status']}, compared {row['base_compared']}, identical "
                  f"{row['base_identical']}, max_abs_diff {row['base_max_abs_diff']}",
                  flush=True)
            rows.append(row)
    return rows


def failures(rows: Sequence[Mapping]) -> list[str]:
    """The rows that fail either comparison, as `corpus level: status, base status`."""
    return [f"{r['corpus']} {r['level']}: {r['status']}, base {r['base_status']}"
            for r in rows if r["status"] not in OK or r["base_status"] not in BASE_OK]


def corpora_of(vault_root: Path, vault_rows: Path = VAULT_ROWS) -> list[Corpus]:
    """The published vaults, then each variant with a vaults row, in settings order.
    A label whose rows give two digests is refused: which vault was run is unknown."""
    shas: dict[str, set[str]] = {}
    for path in sorted((vault_rows / "vaults").glob("*.jsonl")):
        for row in read_jsonl(path):
            shas.setdefault(row["label"], set()).add(row["sha256"])
    twice = sorted(label for label, found in shas.items() if len(found) > 1)
    if twice:
        raise ValueError(f"vaults rows give more than one sha256 for {', '.join(twice)}")
    variants = sorted(shas, key=lambda label: (ORDER.get(label, len(ORDER)), label))
    return [*(Corpus(label, root, False, None) for label, root in PUBLISHED.items()),
            *(Corpus(label, build.vault_dir(label, vault_root), True, *shas[label])
              for label in variants)]


def table_lines(rows: list[dict]) -> list[dict]:
    return [{column: row.get(column) for column in TABLE_COLUMNS} for row in rows]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vault-root", type=Path, default=build.VAULTS,
                        help="the folder the variants were built in")
    parser.add_argument("--vault-rows", type=Path, default=VAULT_ROWS,
                        help="the raw folder whose vaults/ rows name the variants")
    parser.add_argument("--dev", action="store_true",
                        help="allow uncommitted code; rows say +dirty (a trial)")
    parser.add_argument("--table", action="store_true",
                        help="only write the table again from the raw file")
    args = parser.parse_args(argv)
    if args.table:
        rows = read_rows(SLUG, RAW_NAME)
        if not rows:
            raise SystemExit(f"no rows in {RAW_NAME}.jsonl; run the check first")
        print(f"wrote {write_table(SLUG, TABLE, table_lines(rows))}", flush=True)
        return
    stamp = run_base()
    if "+dirty" in stamp["code"]:
        if not args.dev:
            raise SystemExit(f"code {stamp['code']}: the tree has uncommitted changes "
                             "under src; commit first, or pass --dev for a trial")
        if any(p.is_relative_to(REPO_RESULTS) for p in (common.RAW_NEXT, common.SUMMARY)):
            raise SystemExit(f"code {stamp['code']}: a trial writes outside results/; "
                             f"set {common.RESULTS_ENV} to a scratch folder")
    try:
        corpora = corpora_of(args.vault_root, args.vault_rows)
    except ValueError as error:
        raise SystemExit(f"lrr.next.same_subject.vectors: {error}") from None
    print(f"check: {len(corpora)} corpora, code {stamp['code']}, cache "
          f"{embed_module.CACHE}, tolerance {TOLERANCE}", flush=True)
    rows = check(corpora, stamp)
    print(f"wrote {write_rows(SLUG, RAW_NAME, rows)}", flush=True)
    print(f"wrote {write_table(SLUG, TABLE, table_lines(rows))}", flush=True)
    failed = failures(rows)
    if failed:
        raise SystemExit(f"check failed for {len(failed)} rows: {'; '.join(failed)}")


if __name__ == "__main__":
    main()

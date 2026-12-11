"""`run final`: the only producer of reported rows, at one code version.

The code version is taken once, before the work, and every row of every stage
carries it; each pass adds its own start time and load. Stages, in order:

- figures: the corpus beside the synthetic vaults, and the draw pools;
- power: what thirty questions can show, and the v2 file's own counts, from the
  published rows;
- overlap: leakage of the real and the synthetic questions;
- protocol: the funnel from the committed log and question files;
- reproduction: the nine methods on vault-S through this follow-up's index builder,
  against the published rows; bm25 must give them back, or the run stops;
- retrieval: v1 primary, v2 in every condition, 2k primary if it exists, and a check
  of the v1 top-5 lists against those pooled adjudication used.

Rows go to results/raw/next/real_vault/ (or LRR_NEXT_RESULTS); `lrr.next.common`
refuses rows of uncommitted code under the repository's results.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from lrr.corpus import ROOT, load_documents, load_questions, questions_sha
from lrr.next.common import published, reproduce_row, run_base, write_rows
from lrr.next.real_vault.draw import candidates
from lrr.next.real_vault.figures import base_figures, pool_rows, real_figures, unresolved_pairs
from lrr.next.real_vault.notes import RealVault, notes_sha
from lrr.next.real_vault.passage import group_spans
from lrr.next.real_vault.power import power_rows
from lrr.next.real_vault.questions import load_real_questions, question_path
from lrr.next.real_vault.questions import questions_sha as file_sha
from lrr.next.real_vault.rows import protocol_rows, real_overlap_rows, synthetic_overlap_rows
from lrr.next.real_vault.run import (
    Factory,
    build_index_from,
    condition_vault,
    pick,
    registry_for,
    run_pass,
)
from lrr.next.real_vault.settings import (
    CONDITIONS,
    CORPUS,
    DOCS_COMMIT,
    DOCS_ROOT,
    EMBEDDER,
    LOG_FILE,
    PLAN,
    SLUG,
)
from lrr.retrieval.index import Index
from lrr.run_retrieval import CHILD, CHUNK, KS
from lrr.vault.parse import load_vault

STAGES = ("figures", "power", "overlap", "protocol", "reproduction", "retrieval")
SYNTHETIC = ("vault-S", "vault-L", "vault-XL")
FIELDS = ("docs", "mrr", *(f"{m}@{k}" for k in KS for m in ("recall", "complete", "ndcg")))
DETERMINISTIC = ("bm25",)  # no model: must give the published rows back


def _save(name: str, rows: list[dict], base: dict) -> Path:
    path = write_rows(SLUG, name, [{**row, **base} for row in rows])
    print(f"{name}: {len(rows)} rows, {path}", flush=True)
    return path


def figures_stage(rv: RealVault, base: dict, corpora: tuple[str, ...]) -> None:
    existing = load_vault(DOCS_ROOT)
    rows = [real_figures(rv, condition_vault("nocode")),
            {**base_figures(CORPUS, "load_vault", {t: n.text for t, n in existing.notes.items()},
                            existing), "unresolved": unresolved_pairs(existing)}]
    for corpus in corpora:
        vault = load_vault(ROOT / "data" / "vault" / corpus.removeprefix("vault-"))
        rows.append({**base_figures(corpus, "load_vault", load_documents(corpus), vault),
                     "unresolved": unresolved_pairs(vault)})
    _save("corpus", rows, base)
    _save("pools", pool_rows(candidates(rv), PLAN), base)


def files_of(folder: Path) -> dict[str, list[dict]]:
    """The question files that exist: v1, v2 and, if pooling left any out, 2k."""
    return {v: load_real_questions(v, folder) for v in ("1", "2", "2k")
            if question_path(v, folder).exists()}


def reproduce(index: Index, questions: list[dict], factories: dict[str, Factory], base: dict,
              limit: int | None) -> list[dict]:
    """Each method on the synthetic questions, held against the published rows of the
    same questions. Writes the rows, then stops if a method without a model did not
    give the published scores back."""
    out = []
    for name, make in factories.items():
        rows = run_pass(index, name, make(), questions, base)
        write_rows(SLUG, f"reproduce/{index.corpus}__{name}", rows)
        ran = {r["id"] for r in rows}
        old = [r for r in published(index.corpus, name, EMBEDDER) if r["id"] in ran]
        line = {"kind": "published", "corpus": index.corpus, "method": name,
                "embedder": EMBEDDER, "fields": list(FIELDS),
                "deterministic": name in DETERMINISTIC, **reproduce_row(old, rows, FIELDS),
                "published_questions_sha": old[0]["questions_sha"],
                "questions_sha_equal": old[0]["questions_sha"] == rows[0]["questions_sha"],
                "questions_limit": limit}
        out.append(line)
        print(f"reproduction {name}: {line['equal']} of {line['compared']} equal", flush=True)
        if name in DETERMINISTIC and not line["reproduces"]:
            # Stop now rather than after the other methods: nothing after a failed
            # bm25 can be reported.
            _save("reproduction", out, base)
            raise SystemExit(f"{name} did not reproduce the published rows; "
                             "see reproduction.jsonl")
    _save("reproduction", out, base)
    return out


def reproduction_stage(base: dict, store: Path, limit: int | None,
                       only: list[str] | None) -> list[dict]:
    docs, vault = load_documents("vault-S"), load_vault(ROOT / "data" / "vault" / "S")
    index = build_index_from("vault-S", docs, vault, *CHUNK, EMBEDDER, store / "vault-S")
    factories = {n: f for n, f in registry_for("vault-S", docs, vault, EMBEDDER, "primary",
                                                store / "vault-S").items()
                 if not only or n in only}
    questions = pick(load_questions("vault-S"), limit)
    return reproduce(index, questions, factories, {**base, "questions_sha":
                                                   questions_sha("vault-S")}, limit)


def _pool_rows(rows_by_method: dict[str, list[dict]], work: Path) -> list[dict]:
    """How many v1 top-5 lists of this run equal those pooled adjudication showed."""
    path = work / "pool" / "v1_top5.jsonl"
    trial = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    seen = {(t["method"], t["id"]): t["top5"] for t in trial}
    out = []
    for method, rows in rows_by_method.items():
        shared = [r for r in rows if (method, r["id"]) in seen]
        out.append({"kind": "pool_input", "corpus": CORPUS, "method": method,
                    "pool_questions": len(shared),
                    "pool_equal": sum(seen[(method, r["id"])] == r["docs"][:5] for r in shared),
                    "pool_code": sorted({t["code"] for t in trial})})
    return out


def retrieval_stage(rv: RealVault, base: dict, folder: Path, work: Path, store: Path,
                    limit: int | None, only: list[str] | None) -> None:
    files = files_of(folder)
    passes = [("primary", "1")] + [(c, "2") for c in CONDITIONS] + (
        [("primary", "2k")] if "2k" in files else [])
    indexes: dict[str, tuple[RealVault, Index]] = {}
    v1_rows: dict[str, list[dict]] = {}
    for condition, version in passes:
        text = "nocode" if condition == "nocode" else "primary"
        if text not in indexes:
            vault = condition_vault(text)
            indexes[text] = (vault, build_index_from(CORPUS, vault.docs, vault.vault, *CHUNK,
                                                     EMBEDDER, store / text))
        vault, index = indexes[text]
        questions = pick(files[version], limit)
        spans = {q["id"]: group_spans(q, rv) for q in questions}
        settings = {**base, "condition": condition, "questions_version": version,
                    "questions_sha": file_sha(question_path(version, folder))}
        for name, make in registry_for(CORPUS, vault.docs, vault.vault, EMBEDDER, condition,
                                       store / text).items():
            if only and name not in only:
                continue
            rows = run_pass(index, name, make(), questions, settings, spans)
            write_rows(SLUG, f"{CORPUS}__{condition}__q{version}__{name}", rows)
            mean = sum(r["recall@5"] for r in rows) / len(rows)
            print(f"{condition} q{version} {name}: {len(rows)} rows, recall@5 {mean:.3f}",
                  flush=True)
            if (condition, version) == ("primary", "1"):
                v1_rows[name] = rows
    _save("pool_input", _pool_rows(v1_rows, work), base)


def missing_inputs(stages: list[str], questions_dir: Path, work: Path) -> list[Path]:
    """The input files the chosen stages read that do not exist, so that a run stops
    before its first stage instead of after forty minutes of retrieval."""
    needs = {"power": ("2",), "overlap": ("1", "2"), "protocol": ("1", "2", "log"),
             "retrieval": ("1", "2", "top5")}
    paths = {"1": question_path("1", questions_dir), "2": question_path("2", questions_dir),
             "log": questions_dir / LOG_FILE, "top5": work / "pool" / "v1_top5.jsonl"}
    wanted = dict.fromkeys(key for key in ("1", "2", "log", "top5")
                           for stage in stages if key in needs.get(stage, ()))
    return [paths[key] for key in wanted if not paths[key].exists()]


def run_final(args: argparse.Namespace) -> None:
    from lrr.next.real_vault.protocol import load_checked

    missing = missing_inputs(args.stages, args.questions_dir, args.work)
    if missing:
        raise SystemExit("final: missing input files, nothing was run: "
                         + ", ".join(str(path) for path in missing))
    rv = load_checked()
    base = run_base(chunk=list(CHUNK), child=list(CHILD), docs_commit=DOCS_COMMIT,
                    notes_sha=notes_sha(rv.docs))
    base = {k: v for k, v in base.items() if k not in ("at", "load1")} | {
        "run_at": base["at"], "run_load1": base["load1"]}
    print(f"final: code {base['code']}, commit {base['commit']}, stages "
          + " ".join(args.stages), flush=True)
    if "figures" in args.stages:
        figures_stage(rv, base, tuple(args.corpora or SYNTHETIC))
    files = files_of(args.questions_dir)
    if "power" in args.stages:
        realized = Counter(q["subtype"] for q in pick(files["2"], args.limit))
        _save("power", power_rows(sims=args.sims, draws=args.draws, realized=realized), base)
    if "overlap" in args.stages:
        rows = [r for v in ("1", "2") if v in files
                for r in real_overlap_rows(f"tasks-docs-v{v}", pick(files[v], args.limit),
                                           rv.raw)]
        synthetic = synthetic_overlap_rows()
        _save("overlap", rows + (synthetic[:args.limit] if args.limit else synthetic), base)
    if "protocol" in args.stages:
        lines = (args.questions_dir / LOG_FILE).read_text(encoding="utf-8").splitlines()
        _save("protocol", protocol_rows([json.loads(x) for x in lines if x.strip()], files),
              base)
    if "reproduction" in args.stages:
        reproduction_stage(base, args.index_dir, args.limit, args.methods)
    if "retrieval" in args.stages:
        retrieval_stage(rv, base, args.questions_dir, args.work, args.index_dir, args.limit,
                        args.methods)

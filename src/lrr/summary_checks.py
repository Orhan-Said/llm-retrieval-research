"""What a raw retrieval file must pass before it enters a summary table.

Files written in different sessions are compared with each other, so each must say
which code wrote it, on which chunking and question file, and hold each question
once. A file that cannot show this is refused with the command that rewrites it;
nothing is guessed or filled in.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

METRICS = ("recall@5", "complete@5", "recall@10", "mrr", "ndcg@10", "shown_recall@5",
           "shown_complete@5")
# Written only by the methods that have a reranker (pool) or follow links (seeds,
# linked): what the reranker was offered. A method without them is not a stale file.
POOL_METRICS = ("pool_recall", "seed_recall", "linked_recall")
POOL_SIZE = "pool_chunks"
PROVENANCE = ("chunk", "child", "questions_sha", "code")  # must match across files compared
VERSIONS = ("code", "commit")  # see lrr.retrieval.provenance.versions
# What lrr.retrieval.provenance writes when git fails. Two files saying it are not
# known to be the same code, so it is refused like a missing value.
LATENCY_SETTINGS = ("chunk", "questions_sha")  # latency rows record no child chunking
UNNAMED = "unknown"

Runs = dict[tuple[str, str, str], list[dict]]


def made_by(*parts: list[dict]) -> dict[str, str]:
    """The code and the commits behind a table row; several are joined with '|'."""
    return {field: "|".join(sorted({str(r[field]) for part in parts for r in part
                                    if field in r})) for field in VERSIONS}


def lacking(rows: list[dict], fields: Iterable[str]) -> list[str]:
    return [field for field in fields if any(field not in r for r in rows)]


def require_named(label: str, rows: list[dict], rerun: str) -> None:
    """A version that names nothing would make unrelated files look alike."""
    for field in VERSIONS:
        bad = [r[field] for r in rows
               if not isinstance(r[field], str) or r[field] in ("", UNNAMED)]
        if bad:
            raise ValueError(f"{label}: rows carry {field} {bad[0]!r}, which does not name a "
                             f"code version; rerun {rerun}")


def require_versions(path: Path, rows: list[dict], rerun: str) -> None:
    """Rows that do not say which code wrote them cannot be checked against others."""
    missing = lacking(rows, VERSIONS)
    if missing:
        raise ValueError(f"{path.name}: rows lack {', '.join(missing)}, the code version "
                         f"that wrote them; rerun {rerun}")
    require_named(path.name, rows, rerun)


def require_settings(path: Path, rows: list[dict], rerun: str) -> None:
    """Every row written by code that stamps its version also records its chunking and
    its question file, so a file without them is damaged, not old."""
    missing = lacking(rows, PROVENANCE)
    if missing:
        raise ValueError(f"{path.name}: rows lack {', '.join(missing)}, so the chunking or "
                         f"the question file they were scored on is not recorded; rerun "
                         f"{rerun}")


def known_methods(corpus: str, embedder: str) -> set[str]:
    # Imported here: lrr.run_retrieval loads torch, which the summary does not need.
    from lrr.run_retrieval import registry

    return set(registry(corpus, embedder))


def check_method(path: Path, corpus: str, method: str, embedder: str) -> None:
    """A file left from a renamed or removed method would enter every table."""
    if method not in known_methods(corpus, embedder):
        raise ValueError(f"{path.name}: lrr.run_retrieval has no method {method} for "
                         f"{corpus} {embedder}, so the file is left over from a renamed or "
                         "removed method; delete it")


def check_code(runs: Runs, names: dict[tuple[str, str, str], str]) -> None:
    """The files of one corpus and embedder must come from one code version."""
    by_set: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for (corpus, embedder, method), rows in runs.items():
        by_set[corpus, embedder][names[corpus, embedder, method]] = made_by(rows)["code"]
    for (corpus, embedder), codes in by_set.items():
        # '|' joins the codes of one file that holds rows of two runs
        if len(set(codes.values())) > 1 or any("|" in code for code in codes.values()):
            files = ", ".join(f"{name} (code {code})" for name, code in sorted(codes.items()))
            raise ValueError(f"{corpus} {embedder}: the files were written by different code "
                             f"and cannot be compared: {files}; rerun lrr.run_retrieval for "
                             f"{corpus} {embedder}")


def check_ids(corpus: str, method: str, embedder: str, rows: list[dict]) -> None:
    """A file appended to twice would count its questions twice in every mean."""
    repeated = sorted(i for i, n in Counter(r["id"] for r in rows).items() if n > 1)
    if repeated:
        raise ValueError(f"{corpus} {method} {embedder}: question ids repeat: "
                         + ", ".join(repeated))


def absent(corpus: str, method: str, embedder: str, rows: list[dict]) -> tuple[str, ...]:
    """Metrics that a file written before they existed lacks on every row. A metric on
    some rows only means two runs were appended to one file, which is refused."""
    missing = []
    for field in METRICS:
        have = sum(field in r for r in rows)
        if have == 0:
            missing.append(field)
        elif have < len(rows):
            raise ValueError(f"{corpus} {method} {embedder}: {len(rows) - have} of "
                             f"{len(rows)} rows lack {field}")
    return tuple(missing)


def pool_fields(corpus: str, method: str, embedder: str, rows: list[dict]) -> tuple[str, ...]:
    """The pool fields a file carries. On some rows only, two runs were mixed."""
    found = []
    for field in (*POOL_METRICS, POOL_SIZE):
        have = sum(field in r for r in rows)
        if 0 < have < len(rows):
            raise ValueError(f"{corpus} {method} {embedder}: {len(rows) - have} of "
                             f"{len(rows)} rows lack {field}")
        if have:
            found.append(field)
    return tuple(found)


def check_provenance(runs: Runs) -> None:
    """Files of one corpus and embedder are compared with each other, so they must
    come from the same chunking, question file and code. (load_retrieval refuses a
    file that lacks any of these fields before this runs.)"""
    seen: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for (corpus, embedder, method), rows in runs.items():
        for r in rows:
            key = json.dumps([r.get(field) for field in PROVENANCE])
            seen[corpus, embedder][key].add(method)
    for (corpus, embedder), versions in seen.items():
        if len(versions) == 1:
            continue
        values = [json.loads(key) for key in versions]
        fields = [field for i, field in enumerate(PROVENANCE)
                  if len({json.dumps(v[i]) for v in values}) > 1]
        methods = sorted(set().union(*versions.values()))
        raise ValueError(f"{corpus} {embedder}: the files disagree on {', '.join(fields)}: "
                         f"{', '.join(methods)}")


def one_code(path: Path, rows: list[dict], what: str, rerun: str) -> str:
    """The single code version of a timing file, which is written in one run."""
    missing = lacking(rows, VERSIONS)
    if missing:
        raise ValueError(f"{path.name} ({what}): rows lack {', '.join(missing)}; rerun {rerun}")
    require_named(f"{path.name} ({what})", rows, rerun)
    codes = sorted({r["code"] for r in rows})
    if len(codes) > 1:
        raise ValueError(f"{path.name} ({what}): rows come from more than one code version "
                         f"({', '.join(codes)}); rerun {rerun}")
    return codes[0]


def quality_row(path: Path, quality: Runs) -> dict | None:
    """A row of the quality files that share the path's corpus and embedder, if any."""
    corpus, embedder = path.stem.split("__")
    return next((rs[0] for (c, e, _), rs in quality.items() if (c, e) == (corpus, embedder)),
                None)


def same_code_as_quality(path: Path, code: str, what: str, quality: Runs) -> None:
    """Timings are reported beside the scores, so both must come from the same code."""
    corpus, embedder = path.stem.split("__")
    first = quality_row(path, quality)
    if first is not None and code != first["code"]:
        raise ValueError(f"{path.name} ({what}): code {code} differs from code "
                         f"{first['code']} of the retrieval files of {corpus} {embedder}; "
                         "rerun one of them so both come from the same code")


def check_latency(path: Path, rows: list[dict], quality: Runs) -> None:
    """Latency is reported beside the scores, so it must time the same code, chunking
    and questions file as the quality files of its corpus and embedder."""
    corpus, embedder = path.stem.split("__")
    what = "retrieval latency"
    rerun = f"lrr.retrieval.latency for {corpus} {embedder}"
    code = one_code(path, rows, what, rerun)
    missing = lacking(rows, LATENCY_SETTINGS)
    if missing:
        raise ValueError(f"{path.name} ({what}): rows lack {', '.join(missing)}, so the "
                         "chunking or the question file they were timed on is not recorded; "
                         f"rerun {rerun}")
    same_code_as_quality(path, code, what, quality)
    first = quality_row(path, quality)
    if first is None:
        return
    for field in LATENCY_SETTINGS:
        theirs = first[field]
        other = next((r[field] for r in rows if r[field] != theirs), None)
        if other is not None:
            raise ValueError(f"{path.name} ({what}): {field} {other} differs from {theirs} "
                             f"in the retrieval files of {corpus} {embedder}; rerun one of them")


def same_settings(label: str, rows: list[dict], base: list[dict]) -> None:
    """Two conditions that are compared may differ in the corpus or the embedder and
    in nothing else that decides a score."""
    cause = {"code": "the code", "questions_sha": "the question file"}
    for field in PROVENANCE:
        values = sorted({json.dumps(r[field]) for r in (*rows, *base)})
        if len(values) > 1:
            shown = ", ".join(value.strip('"') for value in values)
            raise ValueError(f"{label}: the files disagree on {field} ({shown}), so a "
                             f"difference between them could come from "
                             f"{cause.get(field, 'the chunking')}; rerun lrr.run_retrieval "
                             "for one of them")

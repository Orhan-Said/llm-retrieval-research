"""What the follow-up experiments share: where their rows and tables go, what a row
must say about the code that wrote it, and how a re-run is held against the
published rows.

The published raw rows (results/raw/retrieval and its neighbours) carry the code
version of the main runs, and `lrr.summary` refuses to mix versions. So nothing here
can write there: every path is built from a checked slug and a checked name under
results/raw/next/<slug>/. A follow-up that compares itself with a published method
runs that method again at its own code and reports, through `reproduce_row`, whether
the published per-question scores came back.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Mapping
from math import comb
from pathlib import Path

from lrr import stats
from lrr.corpus import ROOT
from lrr.retrieval.provenance import stamp, versions
from lrr.store import read_rows as read_jsonl
from lrr.summary_checks import UNNAMED, VERSIONS, made_by

# A trial run sets LRR_NEXT_RESULTS to a scratch folder, so that rows written by
# uncommitted code never sit among the results. Published rows are always read from
# the repository.
RESULTS_ENV = "LRR_NEXT_RESULTS"


def results_root(environ: Mapping[str, str] = os.environ) -> Path:
    """The folder the follow-ups write under: results/, or the trial folder."""
    return Path(environ[RESULTS_ENV]) if environ.get(RESULTS_ENV) else ROOT / "results"


REPO_RESULTS = ROOT / "results"
RAW_NEXT = results_root() / "raw" / "next"
SUMMARY = results_root() / "summary"
PUBLISHED_RETRIEVAL = ROOT / "results" / "raw" / "retrieval"
# Folders of the published runs. A follow-up named like one would read as theirs.
RESERVED = frozenset({"retrieval", "bench", "index", "retrieval_latency", "generation",
                      "judge", "kg", "next"})
SLUG = re.compile(r"[a-z][a-z0-9_]*")
PART = r"[A-Za-z0-9][A-Za-z0-9_.@+=-]*"
NAME = re.compile(rf"{PART}(/{PART})?")  # a file name, or one folder and a file name
MANY = 12  # question ids listed in a reproduction row before it says how many more


def check_slug(slug: str) -> str:
    if not SLUG.fullmatch(slug) or slug in RESERVED:
        raise ValueError(f"slug {slug!r}: a follow-up is named with lower-case letters, "
                         f"digits and '_', and not like a folder of the published runs")
    return slug


def raw_dir(slug: str) -> Path:
    """The folder of one follow-up's raw rows, created when first asked for."""
    folder = RAW_NEXT / check_slug(slug)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def raw_path(slug: str, name: str, suffix: str = ".jsonl") -> Path:
    """results/raw/next/<slug>/<name><suffix>. `name` is a file name without its
    suffix, with at most one folder in front; anything that could leave the
    follow-up's folder is refused."""
    if not NAME.fullmatch(name) or ".." in name:
        raise ValueError(f"name {name!r}: letters, digits and _.@+=- only, with at most "
                         "one folder in front")
    return RAW_NEXT / check_slug(slug) / f"{name}{suffix}"


def run_base(**settings: object) -> dict:
    """The fields every row of one pass shares: its settings, the code version, and
    the time and machine load as the pass starts. Call it once, before the work, so a
    file edited during a long run cannot change what its rows say wrote them."""
    return {**settings, **versions(), **stamp()}


def require_versions(label: str, rows: list[dict]) -> None:
    """Every row names the code and the commit that wrote it."""
    for field in VERSIONS:
        if any(field not in row for row in rows):
            raise ValueError(f"{label}: rows lack {field}; take it from run_base()")
        bad = [row[field] for row in rows
               if not isinstance(row[field], str) or row[field] in ("", UNNAMED)]
        if bad:
            raise ValueError(f"{label}: {field} {bad[0]!r} does not name a code version")


def refuse_dirty(label: str, rows: list[dict], target: Path) -> None:
    """Rows and tables in the repository's results come from committed code, so that
    the `code` and `commit` fields of a row describe the code that wrote it. A trial
    folder (see `RESULTS_ENV`) takes anything."""
    dirty = [row["code"] for row in rows if "+dirty" in row["code"]]
    if dirty and target.is_relative_to(REPO_RESULTS):
        raise ValueError(f"{label}: code {dirty[0]} has uncommitted changes; commit first, "
                         f"or set {RESULTS_ENV} to a scratch folder for a trial run")


def same_code(*parts: list[dict]) -> dict[str, str]:
    """The one code version behind these rows, as `made_by` gives it; more than one is
    refused, because a table or a comparison must not mix versions."""
    rows = [row for part in parts for row in part]
    require_versions("rows", rows)
    made = made_by(rows)
    if "|" in made["code"]:
        raise ValueError(f"rows of more than one code version: {made['code']}")
    return made


def _write(path: Path, text: str, replace: bool) -> Path:
    """Write through a temporary file, so a reader never sees half a file."""
    if path.exists() and not replace:
        raise FileExistsError(f"{path} exists; pass replace=True to overwrite it")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)
    return path


def write_rows(slug: str, name: str, rows: list[dict], *, replace: bool = True) -> Path:
    """Write one file of raw rows. The rows must carry `code` and `commit` (see
    `run_base`) and come from one code version."""
    path = raw_path(slug, name)
    if not rows:
        raise ValueError(f"{path.name}: no rows to write")
    require_versions(path.name, rows)
    if len({row["code"] for row in rows}) > 1:
        raise ValueError(f"{path.name}: rows of more than one code version")
    refuse_dirty(path.name, rows, path)
    lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return _write(path, lines, replace)


def append_row(slug: str, name: str, row: dict) -> Path:
    """Add one row to a file that a stopped run resumes from (paid calls). Versions
    are checked per row; `write_table` refuses the file later if two versions met."""
    path = raw_path(slug, name)
    require_versions(path.name, [row])
    refuse_dirty(path.name, [row], path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def read_rows(slug: str, name: str) -> list[dict]:
    """The rows of one raw file; an absent file has none."""
    return read_jsonl(raw_path(slug, name))


def raw_names(slug: str, prefix: str = "") -> list[str]:
    """Names of the follow-up's raw row files, as `read_rows` takes them, sorted."""
    folder = RAW_NEXT / check_slug(slug)
    names = (path.relative_to(folder).with_suffix("").as_posix()
             for path in folder.rglob("*.jsonl"))
    return sorted(name for name in names if name.startswith(prefix))


def write_file(slug: str, name: str, text: str, *, replace: bool = True) -> Path:
    """A file that is not rows (a grading sheet, an export). `name` has its suffix."""
    return _write(raw_path(slug, name, suffix=""), text, replace)


def table_path(slug: str, table: str) -> Path:
    if not SLUG.fullmatch(table):
        raise ValueError(f"table {table!r}: lower-case letters, digits and '_' only")
    return SUMMARY / f"next_{check_slug(slug)}__{table}.csv"


def write_table(slug: str, table: str, rows: list[dict]) -> Path | None:
    """Write results/summary/next_<slug>__<table>.csv. Each row carries the `code` and
    `commit` of the raw rows behind it (`same_code` gives them), and one table holds
    one code version. A row without a column gets an empty cell. No rows removes the
    old file, so a table from an earlier run cannot pass for one from this run."""
    path = table_path(slug, table)
    if not rows:
        path.unlink(missing_ok=True)
        return None
    require_versions(path.name, rows)
    if len({row["code"] for row in rows}) > 1 or "|" in rows[0]["code"]:
        raise ValueError(f"{path.name}: rows of more than one code version")
    refuse_dirty(path.name, rows, path)
    columns = list(dict.fromkeys(column for row in rows for column in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=columns, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def remove_tables(slug: str, keep: tuple[str, ...] = ()) -> list[Path]:
    """Delete this follow-up's summary tables, before a run that rewrites them. The
    tables named in `keep` stay: another command of the follow-up writes them."""
    kept = {table_path(slug, name) for name in keep}
    found = sorted(path for path in SUMMARY.glob(f"next_{check_slug(slug)}__*.csv")
                   if path not in kept)
    for path in found:
        path.unlink()
    return found


def published(corpus: str, method: str, embedder: str = "bge-base") -> list[dict]:
    """The published per-question rows of one retrieval run, sorted by question id.
    Read only: nothing in this module writes to that folder."""
    path = PUBLISHED_RETRIEVAL / f"{corpus}__{method}__{embedder}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no published rows at {path}")
    return sorted(read_jsonl(path), key=lambda row: row["id"])


def _apart(old: object, new: object) -> float | None:
    """How far two cells are apart: a number for two numbers, else None."""
    numbers = (int, float)
    if (isinstance(old, numbers) and isinstance(new, numbers)
            and not isinstance(old, bool) and not isinstance(new, bool)):
        return abs(float(old) - float(new))
    return None


def reproduce_row(published_rows: list[dict], rerun_rows: list[dict],
                  fields: tuple[str, ...], key: str = "id",
                  tolerance: float = 0.0) -> dict:
    """Whether a re-run gave what was published, question by question. Numbers may
    differ by `tolerance`; anything else (a list of notes) must be equal. The row
    says how many questions both have, how many are equal on every field, which
    differ, the largest numeric gap, and which code wrote the published rows."""
    old = {row[key]: row for row in published_rows}
    new = {row[key]: row for row in rerun_rows}
    shared = sorted(old.keys() & new.keys())
    largest, differing = 0.0, []
    for item in shared:
        gaps = [(_apart(old[item].get(f), new[item].get(f)),
                 old[item].get(f) == new[item].get(f)) for f in fields]
        largest = max([largest, *(gap for gap, _ in gaps if gap is not None)])
        if any(gap > tolerance if gap is not None else not equal for gap, equal in gaps):
            differing.append(str(item))
    listed = " ".join(differing[:MANY]) + (
        f" and {len(differing) - MANY} more" if len(differing) > MANY else "")
    made = made_by(published_rows)
    return {"compared": len(shared), "equal": len(shared) - len(differing),
            "differing": listed, "max_abs_diff": largest,
            "only_published": len(old.keys() - new.keys()),
            "only_rerun": len(new.keys() - old.keys()),
            "reproduces": bool(shared) and not differing and old.keys() == new.keys(),
            "published_code": made["code"], "published_commit": made["commit"]}


def paired_row(a: list[float], b: list[float]) -> dict:
    """a against b on the same questions, in the same order: both means, the paired
    bootstrap of `lrr.stats.paired_diff`, and on how many questions a is ahead or
    behind, so a mean lead can be told from a few large wins."""
    if len(a) != len(b):
        raise ValueError("paired samples must cover the same questions in the same order")
    pairs = list(zip(a, b, strict=True))
    return {"n": len(a), "mean_a": sum(a) / len(a), "mean_b": sum(b) / len(b),
            **stats.paired_diff(a, b),
            "differing": sum(x != y for x, y in pairs),
            "ahead": sum(x > y for x, y in pairs), "behind": sum(x < y for x, y in pairs)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm's step-down adjustment for a family of tests, in the order given. The
    report's rule stays unadjusted intervals; this is for a follow-up that names a
    family of primary comparisons in advance."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def sign_p(ahead: int, behind: int) -> float:
    """Exact two-sided sign test: the chance of a split at least this uneven among
    the questions that differ, if either direction were equally likely. Ties are left
    out by the caller. With no differing question there is nothing to test, so 1."""
    if ahead < 0 or behind < 0:
        raise ValueError("counts of questions cannot be negative")
    total = ahead + behind
    tail = sum(comb(total, k) for k in range(min(ahead, behind) + 1)) / 2**total
    return min(1.0, 2 * tail)

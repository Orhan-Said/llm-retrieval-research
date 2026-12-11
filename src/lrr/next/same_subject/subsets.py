"""The pre-declared question subsets and their comparisons.

`codeword` questions name an asked-about project: by its full title
(`codeword/project`, 28) or through a meeting whose title holds its codeword
(`codeword/meeting`, 16). Of the rest, 13 contain the stem "project", which every
mention also contains (`project-word`); the other 103 share no stem with any added
text and are the negative control. Every comparison here is descriptive.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from lrr.next.same_subject.stems import stems
from lrr.stats import paired_diff
from lrr.summary import DECIMALS
from lrr.summary_checks import made_by

SUBSETS = ("codeword", "codeword/project", "codeword/meeting", "project-word", "control")


def _named(pattern: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(pattern)}\b", text) is not None


def codeword_ids(questions: Sequence[dict], projects: Sequence[str]) -> dict[str, list[str]]:
    """Ids of the answerable questions in each subset, in file order."""
    answerable = [q for q in questions if q["evidence"]]
    words = [p.removeprefix("Project ") for p in projects]
    out: dict[str, list[str]] = {name: [] for name in SUBSETS}
    word_stems = stems([q["question"] for q in answerable])
    for q, found in zip(answerable, word_stems, strict=True):
        text = q["question"]
        if any(_named(p, text) for p in projects):
            out["codeword/project"].append(q["id"])
        elif any(_named(w, text) for w in words):
            out["codeword/meeting"].append(q["id"])
        elif "project" in found:
            out["project-word"].append(q["id"])
        else:
            out["control"].append(q["id"])
    kept = set(out["codeword/project"]) | set(out["codeword/meeting"])
    out["codeword"] = [q["id"] for q in answerable if q["id"] in kept]
    return out


def _keep(rows: list[dict], ids: Sequence[str]) -> list[int]:
    wanted = set(ids)
    return [i for i, r in enumerate(rows) if r["id"] in wanted]


def _cells(diff: dict) -> dict:
    return {k: round(v, DECIMALS) for k, v in diff.items()}


def subset_pair(rows: list[dict], base: list[dict], ids: Sequence[str], metric: str) -> dict:
    """`rows` minus `base` on the subset, paired by position (same ids, same order)."""
    keep = _keep(rows, ids)
    if [rows[i]["id"] for i in keep] != [base[i]["id"] for i in keep]:
        raise ValueError("subset rows are not paired by question")
    mine, theirs = [rows[i][metric] for i in keep], [base[i][metric] for i in keep]
    return {"n": len(keep), "metric": metric, **_cells(paired_diff(mine, theirs)),
            "differing": sum(a != b for a, b in zip(mine, theirs, strict=True)),
            **made_by(rows, base)}


def subset_contrast(files: Mapping[str, list[dict]], ids: Sequence[str], metric: str) -> dict:
    """The lead of method over baseline now minus then, on the subset; `files` holds the
    four row lists in the order of `lrr.summary_contrasts.contrast`."""
    mine, theirs, mine_then, theirs_then = files.values()
    if len({tuple(r["id"] for r in rows) for rows in files.values()}) > 1:
        raise ValueError(f"{', '.join(files)}: not the same questions in the same order")
    keep = _keep(mine, ids)
    now = [mine[i][metric] - theirs[i][metric] for i in keep]
    then = [mine_then[i][metric] - theirs_then[i][metric] for i in keep]
    return {"n": len(keep), "metric": metric, **_cells(paired_diff(now, then)),
            "differing": sum(abs(a - b) > 1e-9 for a, b in zip(now, then, strict=True)),
            **made_by(*files.values())}

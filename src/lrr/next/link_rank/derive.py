"""The rows derived from a corpus's method rows: the bonus sweep and the checks.

They are computed from the files on disk, so they can be written again without
re-running the reranker. They must be computed by the code that wrote the method rows:
a derived row computed by other code would pass for that code's result, so a code
version that differs from the method rows' is refused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lrr import run_retrieval
from lrr.next.common import published, read_rows, run_base, same_code, write_rows
from lrr.next.link_rank import checks
from lrr.next.link_rank.settings import BETA, METHODS, REFERENCES, SLUG, TOP
from lrr.next.link_rank.sweep import sweep_rows

SCORE_FIELDS = ("docs", "mrr", *(f"{m}@{k}" for k in run_retrieval.KS
                                 for m in ("recall", "complete", "ndcg")))


def method_rows(corpus: str) -> dict[str, list[dict]]:
    """The method rows of one corpus, by method; a missing file is an error."""
    found = {name: read_rows(SLUG, f"{corpus}__{name}__bge-base") for name in METHODS}
    missing = [name for name, rows in found.items() if not rows]
    if missing:
        raise FileNotFoundError(f"{corpus}: no rows for {', '.join(missing)}; run --stages "
                                "quality first")
    return found


def check_rows(corpus: str, rows: dict[str, list[dict]]) -> list[dict]:
    ge = rows["graph_expand"]
    out = [checks.reproduction(corpus, name, published(corpus, name), rows[name],
                               SCORE_FIELDS) for name in REFERENCES]
    out += [checks.same_pool(rows[name], ge) for name in METHODS if name not in REFERENCES]
    out += [checks.beta0(rows["link_bonus"], ge), checks.beta0(rows["link_both"],
                                                                rows["link_context"])]
    out += [checks.offline_equals_online(rows[name], TOP, BETA)
            for name in ("link_bonus", "link_both")]
    out.append(checks.seed_logit_drift(rows["link_context"], rows["link_bonus"]))
    for name in METHODS:
        out += checks.counts(rows[name])
    return out


def derive(corpus: str, questions: Sequence[dict], base: Mapping | None = None) -> None:
    """Write the sweep and check rows of one corpus. `base` is the one the runner took
    as its process started: the code loaded then is the code that runs now, even if a
    file in the checkout changed since. Without it, the code is read again."""
    rows = method_rows(corpus)
    made = same_code(*rows.values())
    base = dict(base) if base is not None else run_base()
    if base["code"] != made["code"]:
        raise ValueError(f"{corpus}: method rows are of code {made['code']}, this is "
                         f"{base['code']}; run the quality stage again at this code")
    sweep = sweep_rows(rows["link_bonus"], rows["link_both"], questions, base)
    path = write_rows(SLUG, f"{corpus}__sweep__bge-base", sweep)
    print(f"derive sweep: {len(sweep)} rows, {path}", flush=True)
    found = [{**row, **base} for row in check_rows(corpus, rows)]
    path = write_rows(SLUG, f"checks__{corpus}", found)
    failed = [f"{r['check']}/{r['method']}" for r in found if r["passed"] != r["n"]]
    print(f"derive checks: {len(found)} rows, {len(failed)} not passed on every question"
          f"{': ' + ', '.join(failed) if failed else ''}, {path}", flush=True)

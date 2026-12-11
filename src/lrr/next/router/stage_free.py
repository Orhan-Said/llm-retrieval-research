"""The LLM-free stage: train the classifier, route every question with every LLM-free
router and setting, answer the structured questions with gold queries, re-run the
text methods against the published rows, and compute the evidence-level ceiling.

Every row of the stage carries the code and commit taken once as it starts
(`run_base`), so one stage writes one code version.
"""

from __future__ import annotations

import numpy as np

from lrr.corpus import load_questions, questions_sha
from lrr.next.common import published, run_base, write_rows
from lrr.next.router import classifier, gold
from lrr.next.router.ceiling import (
    EMBEDDER,
    TEXT_METHODS,
    ceiling_rows,
    load_index,
    reproduction,
    rerun,
)
from lrr.next.router.routing import PATTERNS, PRIMARY_PATTERN, keyword_route, route_rows

SLUG = "router"
CORPORA = {"vault": "vault-S", "musique": "musique"}  # question file of each corpus
Routes = dict[tuple[str, str], dict[str, bool]]


def setting_name(lam: float, threshold: float, seeds: int) -> str:
    return f"lambda={lam};threshold={threshold};seeds={seeds}"


def train_rows(model: dict, base: dict) -> tuple[dict, dict]:
    """The training record and the fitted model, each one row."""
    from lrr.embed import EMBEDDERS, device

    chosen = [c for c in model["cv"] if c["lambda"] == model["lambda"]]
    training = {**base, "seeds": model["seeds"], **model["counts"],
                "positives": model["positives"],
                "ghost_template_false_kept": model["ghost_template_false_kept"],
                "lambda_chosen": model["lambda"], "cv": model["cv"], "embedder": EMBEDDER,
                "embed_revision": EMBEDDERS[EMBEDDER][1], "device": device(),
                "chosen_f1_mean": chosen[0]["f1_mean"]}
    fitted = {**base, "lambda": model["lambda"], "threshold": classifier.THRESHOLD,
              "seeds": model["seeds"], "weights": model["weights"].tolist(),
              "centre": model["centre"].tolist(), "spread": model["spread"].tolist()}
    return training, fitted


def classifier_routes(model: dict, tests: dict[str, np.ndarray],
                      seed_counts: tuple[int, ...]) -> list[tuple[str, bool, str, list[bool],
                                                                  list[float]]]:
    """(setting, primary, corpus, routed, scores) for every sweep setting. The kept
    questions of the first k seeds are those of all seeds whose seed is among the
    first k: dropping repeats keeps the lowest seed, so redoing it gives the same."""
    out = []
    seeds, primary_k = model["seeds"], len(model["seeds"])
    for k in seed_counts:
        inside = np.isin(np.array([q["seed"] for q in model["questions"]]), seeds[:k])
        for lam in classifier.LAMBDAS:
            fitted = classifier.model_of(model["x"][inside], model["y"][inside], lam)
            for threshold in classifier.SWEEP_THRESHOLDS:
                primary = (k == primary_k and lam == model["lambda"]
                           and threshold == classifier.THRESHOLD)
                for corpus, x in tests.items():
                    scores = classifier.scores_of(fitted, x)
                    out.append((setting_name(lam, threshold, k), primary, corpus,
                                [bool(s >= threshold) for s in scores],
                                [round(float(s), 6) for s in scores]))
    return out


def all_routes(model: dict, questions: dict[str, list[dict]], tests: dict[str, np.ndarray],
               seed_counts: tuple[int, ...], gold_ids: set[str], outcomes: dict[str, str],
               base: dict) -> list[dict]:
    rows = []
    for corpus, qs in questions.items():
        mine = {**base, "questions_sha": questions_sha(CORPORA[corpus])}
        found = outcomes if corpus == "vault" else {}
        for name, pattern in PATTERNS.items():
            routed = [keyword_route(q["question"], pattern) for q in qs]
            rows += route_rows(corpus, "keyword", name, name == PRIMARY_PATTERN, qs, routed,
                               [None] * len(qs), gold_ids, found, mine)
        rows += route_rows(corpus, "label_oracle", "sql_friendly", True, qs,
                           [bool(q["sql_friendly"]) for q in qs], [None] * len(qs), gold_ids,
                           found, mine)
    for setting, primary, corpus, routed, scores in classifier_routes(model, tests,
                                                                     seed_counts):
        mine = {**base, "questions_sha": questions_sha(CORPORA[corpus])}
        rows += route_rows(corpus, "classifier", setting, primary, questions[corpus], routed,
                           list(scores), gold_ids, outcomes if corpus == "vault" else {}, mine)
    return rows


def primary_routes(route_rows_: list[dict]) -> Routes:
    """The vault routes of the primary setting of each router, and always_text."""
    out: Routes = {}
    for r in route_rows_:
        if r["corpus"] == "vault" and r["primary"]:
            out.setdefault((r["router"], r["setting"]), {})[r["id"]] = r["routed_sql"]
    ids = {r["id"] for r in route_rows_ if r["corpus"] == "vault"}
    out[("always_text", "none")] = dict.fromkeys(sorted(ids), False)
    return out


def run_llm_free(train_seeds: int, sizes: tuple[str, ...], limit: int) -> None:
    """The whole stage; prints one line per step with its counts."""
    base = run_base(stage="llm-free", slug=SLUG)
    vault, musique = load_questions("vault-S"), load_questions("musique")
    texts = {q["question"] for q in vault + musique}
    seeds = classifier.TRAIN_SEEDS[:train_seeds]
    model = classifier.train(seeds, texts)
    training, fitted = train_rows(model, base)
    write_rows(SLUG, "training", [training])
    write_rows(SLUG, "model", [fitted])
    print(f"training: seeds {len(seeds)}, kept {training['kept']}, dropped_test "
          f"{training['dropped_test']}, dropped_dup {training['dropped_dup']}, positives "
          f"{training['positives']}, lambda {model['lambda']}", flush=True)

    golds = {size: gold.gold_rows(size, vault) for size in sizes}
    write_rows(SLUG, "gold", [{**base, "questions_sha": questions_sha("vault-S"), **r}
                              for size in sizes for r in golds[size]])
    for size in sizes:
        rows = golds[size]
        print(f"gold {size}: {len(rows)} questions, {sum(r['em'] == 1.0 for r in rows)} "
              f"exact, build {rows[0]['build_s']} s", flush=True)

    db, kinds, _ = gold.database("S")
    gold_ids = {r["id"] for r in golds["S"] if r["em"] == 1.0} if "S" in golds else {
        r["id"] for r in gold.gold_rows("S", vault) if r["em"] == 1.0}
    outcomes = {q["id"]: gold.sql_outcome(db, q, gold.gold_for(db, kinds, q)) for q in vault}
    tests = {"vault": classifier.embed_questions([q["question"] for q in vault]),
             "musique": classifier.embed_questions([q["question"] for q in musique])}
    # The sweep's seed counts that fit, and always the primary count (all seeds).
    counts = tuple(sorted({k for k in classifier.SWEEP_SEEDS if k <= len(seeds)}
                          | {len(seeds)}))
    routes = all_routes(model, {"vault": vault, "musique": musique}, tests, counts, gold_ids,
                        outcomes, base)
    write_rows(SLUG, "routes", routes)
    settings = {(r["router"], r["setting"]) for r in routes}
    print(f"routes: {len(routes)} rows, {len(settings)} router settings, gold_reachable "
          f"{len(gold_ids)}", flush=True)
    run_text(vault, golds, primary_routes(routes), sizes, limit, base)


def run_text(vault: list[dict], golds: dict[str, list[dict]], routes: Routes,
             sizes: tuple[str, ...], limit: int, base: dict) -> None:
    """Re-run the text methods, check them against the published rows, and compute
    the ceiling. With `limit`, only the first answerable questions are run and the
    published rows are cut to the same questions (the row says so)."""
    answerable = [q for q in vault if q["evidence"]]
    asked = answerable[:limit] if limit else answerable
    groups = {q["id"]: len(q["evidence"]) for q in vault}
    reproduced, ceiling = [], []
    for size in sizes:
        corpus = f"vault-{size}"
        index = load_index(corpus)
        gold_em = {r["id"]: r["em"] for r in golds[size]}
        for method in TEXT_METHODS:
            rows = rerun(index, method, asked, base)
            write_rows(SLUG, f"retrieval__{corpus}__{method}", rows)
            ids = {r["id"] for r in rows}
            old = [r for r in published(corpus, method, EMBEDDER) if r["id"] in ids]
            check = {**base, **reproduction(corpus, method, old, rows),
                     "limit": limit or None}
            reproduced.append(check)
            ceiling += [{**base, **r} for r in ceiling_rows(size, method, rows, gold_em,
                                                            groups, routes)]
            print(f"retrieval {corpus} {method}: {len(rows)} questions, reproduces "
                  f"{check['reproduces']} ({check['equal']} of {check['compared']} equal)",
                  flush=True)
    write_rows(SLUG, "reproduce", reproduced)
    write_rows(SLUG, "ceiling", ceiling)
    print(f"ceiling: {len(ceiling)} rows over {len(sizes)} sizes", flush=True)

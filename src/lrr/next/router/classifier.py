"""The classifier router (R2): logistic regression over the question's query embedding.

It is trained only on questions generated from five other seeds of the vault
generator, labelled with `sql_friendly`, so it never sees a test question; texts
equal to a test text are dropped first (25 of them are the seed-independent ghost
questions of `build_unanswerable`). Other seeds give other names under the same
templates, so what it learns is the wording of the templates: its score says how
well routing transfers to new entity names, not to new phrasings.

scikit-learn is not a dependency, so the fit is written out: mean log loss plus an
L2 penalty on the weights (not the bias), minimised by scipy's L-BFGS-B from zeros,
which is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict

import numpy as np
from scipy.optimize import minimize

from lrr.vault.build import SEED
from lrr.vault.questions import build_questions

# Five seeds give every template about five times. Seeds other than the test seed
# coin other names, and any text equal to a test text is dropped.
TRAIN_SEEDS = tuple(SEED + s for s in range(1, 6))
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)
# The plain decision rule of logistic regression; not tuned on anything.
THRESHOLD = 0.5
SWEEP_THRESHOLDS = (0.3, 0.5, 0.7)
SWEEP_SEEDS = (1, 3, 5)  # the first k of TRAIN_SEEDS
EMBEDDER = "bge-base"  # what dense retrieval embeds the query with, prefix included
SCALE_FLOOR = 1e-6  # keeps a constant feature from dividing by zero
MAX_ITER = 1000
TIE_DECIMALS = 6  # mean F1 equal to this many decimals is a tie, won by the larger lambda
# The template whose False examples the test-text drop removes (the ghost questions).
GHOST_TEMPLATE = re.compile(r"Who leads Project \S+\?")

Vectors = Callable[[list[str]], np.ndarray]


def embed_questions(texts: list[str]) -> np.ndarray:
    """The query embedding `graph_expand` computes too, not written to the cache."""
    from lrr.embed import embed  # imported here: loading torch is slow and tests fake it

    return embed(texts, EMBEDDER, query=True, cache=False)


def training_questions(seeds: tuple[int, ...], test_texts: set[str]) -> tuple[list[dict],
                                                                              dict]:
    """The questions of `seeds`, in seed order, without any text equal to a test text
    and without repeated texts (the lowest seed keeps its copy)."""
    made = [{**asdict(q), "seed": seed} for seed in seeds for q in build_questions(seed)]
    fresh = [q for q in made if q["question"] not in test_texts]
    seen: set[str] = set()
    kept = []
    for q in fresh:
        if q["question"] not in seen:
            seen.add(q["question"])
            kept.append(q)
    return kept, {"dropped_test": len(made) - len(fresh), "dropped_dup": len(fresh) - len(kept),
                  "kept": len(kept)}


def ghost_false_kept(kept: list[dict]) -> int:
    """How many False examples of the ghost template survived the drop."""
    return sum(1 for q in kept
               if GHOST_TEMPLATE.fullmatch(q["question"]) and not q["sql_friendly"])


def standardise(train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Scale every array with the training mean and population spread; new arrays."""
    centre = train.mean(axis=0)
    spread = train.std(axis=0, ddof=0) + SCALE_FLOOR
    return tuple((part - centre) / spread for part in (train, *others))


def _with_bias(x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((x.shape[0], 1))])


def fit(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Weights with the bias last, minimising mean log loss + lam / (2n) * |w|^2."""
    design = _with_bias(np.asarray(x, dtype=float))
    target = np.asarray(y, dtype=float)
    n = design.shape[0]
    penalised = np.ones(design.shape[1])
    penalised[-1] = 0.0

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = design @ w
        # log(1 + e^z) - y z, written to stay finite for large |z|
        value = float(np.mean(np.logaddexp(0.0, z) - target * z))
        value += lam / (2 * n) * float(np.sum((w * penalised) ** 2))
        grad = design.T @ (_sigmoid(z) - target) / n + lam / n * w * penalised
        return value, grad

    result = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": MAX_ITER})
    if not result.success:
        raise RuntimeError(f"logistic fit did not converge (lambda {lam}): {result.message}")
    return np.asarray(result.x)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def proba(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return _sigmoid(_with_bias(np.asarray(x, dtype=float)) @ w)


def route(x: np.ndarray, w: np.ndarray, threshold: float) -> np.ndarray:
    """True where a question goes to the structured path."""
    return proba(x, w) >= threshold


def f1(y: np.ndarray, pred: np.ndarray) -> float:
    """F1 of the positive class; 0 when there is no positive on either side."""
    truth = np.asarray(y).astype(bool)
    guess = np.asarray(pred).astype(bool)
    tp = int(np.sum(truth & guess))
    wrong = int(np.sum(truth ^ guess))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + wrong)


def cv_scores(x: np.ndarray, y: np.ndarray, seeds: np.ndarray, grid: tuple[float, ...],
              threshold: float = THRESHOLD) -> dict[float, list[float]]:
    """F1 per held-out seed for every lambda. Scaling is fitted inside each fold on
    the training folds only, so the held-out seed plays no part in it."""
    folds = sorted({int(s) for s in seeds})
    out: dict[float, list[float]] = {lam: [] for lam in grid}
    for held in folds:
        inside = seeds != held
        train_x, test_x = standardise(x[inside], x[~inside])
        for lam in grid:
            w = fit(train_x, y[inside], lam)
            out[lam].append(f1(y[~inside], route(test_x, w, threshold)))
    return out


def choose_lambda(mean_f1: dict[float, float]) -> float:
    """The largest mean F1; a tie goes to the larger lambda, the simpler model."""
    return max(mean_f1, key=lambda lam: (round(mean_f1[lam], TIE_DECIMALS), lam))


def arrays(questions: list[dict], vectors: Vectors) -> tuple[np.ndarray, np.ndarray,
                                                            np.ndarray]:
    x = np.asarray(vectors([q["question"] for q in questions]), dtype=float)
    y = np.array([int(q["sql_friendly"]) for q in questions])
    seeds = np.array([q["seed"] for q in questions])
    return x, y, seeds


def model_of(x: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """A fit on all of `x`, with the scaling it was fitted under."""
    centre, spread = x.mean(axis=0), x.std(axis=0, ddof=0) + SCALE_FLOOR
    (scaled,) = standardise(x)
    return {"lambda": lam, "weights": fit(scaled, y, lam), "centre": centre, "spread": spread}


def decide(model: dict, x: np.ndarray, threshold: float) -> np.ndarray:
    return route((np.asarray(x, dtype=float) - model["centre"]) / model["spread"],
                 model["weights"], threshold)


def scores_of(model: dict, x: np.ndarray) -> np.ndarray:
    return proba((np.asarray(x, dtype=float) - model["centre"]) / model["spread"],
                 model["weights"])


def train(seeds: tuple[int, ...], test_texts: set[str], vectors: Vectors = embed_questions,
          grid: tuple[float, ...] = LAMBDAS) -> dict:
    """The primary fit: lambda by leave-one-seed-out F1, then a fit on every seed."""
    kept, counts = training_questions(seeds, test_texts)
    x, y, fold = arrays(kept, vectors)
    cv = cv_scores(x, y, fold, grid)
    means = {lam: float(np.mean(scores)) for lam, scores in cv.items()}
    lam = choose_lambda(means)
    return {**model_of(x, y, lam), "seeds": list(seeds), "counts": counts,
            "positives": int(y.sum()), "ghost_template_false_kept": ghost_false_kept(kept),
            "cv": [{"lambda": g, "f1_mean": means[g], "f1_per_fold": cv[g]} for g in grid],
            "questions": kept, "x": x, "y": y}

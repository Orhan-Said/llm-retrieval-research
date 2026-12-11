"""The write plan of benchmark 2, the live rows after each phase, scoring by the
current vector of each returned id, and the visibility checks.

Updates give rows the vectors of other updated rows (a seeded permutation without
fixed points), so the set of vectors does not change: only scoring by id, against
the vector each id holds now, finds a store that ignored an update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lrr.next.store_ops.meta import SCORE_TOLERANCE, ChunkMeta
from lrr.next.store_ops.settings import (
    DELETE_SHARE,
    SEED,
    UPDATE_SHARE,
    VISIBLE_SAMPLE,
    K,
    held_out_divisions,
)

PHASES = ("base", "inserted", "inserted_maintained", "updated", "deleted",
          "deleted_maintained")
VECTOR_TOLERANCE = 1e-6  # largest absolute difference for "the expected vector came back"


@dataclass(frozen=True)
class WritePlan:
    base: tuple[int, ...]
    insert: tuple[int, ...]
    update: tuple[int, ...]  # row update[j] gets the vector of row update_from[j]
    update_from: tuple[int, ...]
    delete: tuple[int, ...]
    visible_insert: tuple[int, ...]
    visible_update: tuple[int, ...]
    visible_delete: tuple[int, ...]


def _ints(values: np.ndarray) -> tuple[int, ...]:
    return tuple(int(v) for v in values)


def plan_writes(meta: ChunkMeta, seed: int = SEED, held_out: range | None = None,
                updates: int | None = None, deletes: int | None = None,
                visible: int = VISIBLE_SAMPLE) -> WritePlan:
    """Base rows, the rows that arrive as inserts (the held-out divisions), the
    updates, the deletes and the visibility samples, all drawn from one seed. The
    sizes default to the shares in settings: 1,000 updates and 3,440 deletes at XL."""
    n = len(meta)
    held = held_out if held_out is not None else held_out_divisions(int(meta.division.max()) + 1)
    inserted = np.isin(meta.division, np.array(list(held)))
    insert, base = np.flatnonzero(inserted), np.flatnonzero(~inserted)
    rng = np.random.default_rng(seed)
    present = np.arange(n)
    update_n = updates if updates is not None else round(n * UPDATE_SHARE)
    delete_n = deletes if deletes is not None else round(n * DELETE_SHARE)
    order = rng.permutation(rng.choice(present, update_n, replace=False))
    source = np.roll(order, -1)  # a cycle through all of them: no row keeps its vector
    delete = np.sort(rng.choice(present, delete_n, replace=False))

    def sample(pool: np.ndarray) -> tuple[int, ...]:
        return _ints(np.sort(rng.choice(pool, min(visible, len(pool)), replace=False)))

    return WritePlan(base=_ints(base), insert=_ints(insert), update=_ints(order),
                     update_from=_ints(source), delete=_ints(delete),
                     visible_insert=sample(insert), visible_update=sample(order),
                     visible_delete=sample(delete))


def updated_vectors(plan: WritePlan, vectors: np.ndarray) -> np.ndarray:
    """All rows' vectors after the update (a new array)."""
    changed = np.array(vectors)
    changed[list(plan.update)] = vectors[list(plan.update_from)]
    return changed


def contents_after(phase: str, plan: WritePlan,
                   vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The live ids (sorted) and their vectors after a phase."""
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    ids = np.array(sorted(plan.base if phase == "base" else plan.base + plan.insert))
    current = vectors if phase in PHASES[:3] else updated_vectors(plan, vectors)
    if phase.startswith("deleted"):
        ids = ids[~np.isin(ids, np.array(plan.delete))]
    return ids, current[ids]


def phase_scores(rows_per_query: list[list[int]], live_ids: np.ndarray,
                 live_vectors: np.ndarray, queries: np.ndarray, k: int = K,
                 m: np.ndarray | None = None) -> dict[str, Any]:
    """Recall of each answer against the exact answer over the live rows (and the
    filter `m`, indexed by id), scoring each returned id by the vector it holds now.
    A returned id that is not live is a ghost and a violation; one that fails the
    filter is a violation; neither counts as found."""
    size = max(int(live_ids.max()) + 1, len(m) if m is not None else 0,
               *(r + 1 for rows in rows_per_query for r in rows if r >= 0))
    current = np.zeros((size, live_vectors.shape[1]), dtype=np.float32)
    current[live_ids] = live_vectors
    live = np.zeros(size, dtype=bool)
    live[live_ids] = True
    passing = live & (np.pad(m, (0, size - len(m))) if m is not None else True)
    pool = np.flatnonzero(passing)
    depth = min(k, len(pool))
    scores = queries @ current[pool].T
    kth = -np.sort(-scores, axis=1)[:, depth - 1]
    recall, violations, ghosts, short = [], 0, 0, 0
    for q, rows in enumerate(rows_per_query):
        unique = list(dict.fromkeys(rows))
        ghosts += sum(1 for r in unique if not (0 <= r < size) or not live[r])
        violations += sum(1 for r in unique if not (0 <= r < size) or not passing[r])
        found = [r for r in unique if 0 <= r < size and passing[r]]
        hits = int((current[found] @ queries[q] >= kth[q] - SCORE_TOLERANCE).sum()) if found else 0
        recall.append(hits / depth)
        short += len(rows) < k
    return {"recall_per_query": recall, "violations": violations, "ghosts": ghosts,
            "short": short}


def new_row_recall(rows_per_query: list[list[int]], truth_top: list[list[int]],
                   inserted: set[int]) -> float | None:
    """Among exact top-ten rows that are inserted rows, the share returned."""
    wanted = found = 0
    for rows, top in zip(rows_per_query, truth_top, strict=True):
        new = [r for r in top if r in inserted]
        wanted += len(new)
        found += len(set(new) & set(rows))
    return found / wanted if wanted else None


def visibility(store: Any, ids: list[int], vectors: dict[int, np.ndarray],
               deleted: bool, k: int = K) -> dict[str, int]:
    """`lookup`: the row comes back by id with its expected vector (deleted: does not
    come back). `exact`: a self-query through the store's exact path finds it in the
    top k (deleted: does not)."""
    found = store.lookup(list(ids))
    if deleted:
        lookup_ok = sum(1 for i in ids if i not in found)
    else:
        lookup_ok = sum(1 for i in ids if i in found and float(
            np.abs(found[i] - vectors[i]).max()) <= VECTOR_TOLERANCE)
    exact_ok = sum(1 for i in ids
                   if (i in store.exact_search(vectors[i], k)) != deleted)
    return {"lookup_ok": lookup_ok, "exact_ok": exact_ok}


def approx_visible(store: Any, variant: str, ids: list[int], vectors: dict[int, np.ndarray],
                   deleted: bool, k: int = K) -> int:
    """The same self-query through the store's approximate path; a miss here is a
    recall loss, not invisibility."""
    return sum(1 for i in ids if (i in store.search(vectors[i], k, variant, None)) != deleted)

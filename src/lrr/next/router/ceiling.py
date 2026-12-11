"""The evidence-level ceiling of routing (H2), and the text methods it rests on.

With a perfect query writer (the gold queries) and a fallback that always works, a
router can only add questions whose answer becomes reachable: a question it sends to
SQL that has a gold query is reached exactly; every other question is reached when
the five contexts the generator sees hold every evidence group (`shown_complete@5`).
So the ceiling can only be zero or positive, and a question with more than five
evidence groups is out of every five-context text path's reach whatever it ranks.

The text methods are run again at this code (the published rows carry an older code
version), scored exactly like `lrr.run_retrieval.run`, and held against the
published rows with `lrr.next.common.reproduce_row`. Nothing here writes into
results/raw/retrieval, and nothing writes passage embeddings into data/: a corpus
whose passage embeddings are not cached is refused.
"""

from __future__ import annotations

import hashlib

from lrr.corpus import chunk_documents, count_tokens, load_documents, questions_sha
from lrr.embed import CACHE, EMBEDDERS
from lrr.next.common import paired_row, reproduce_row, same_code
from lrr.retrieval.index import Index, build_index
from lrr.run_retrieval import CHILD, CHUNK, SHOWN_K, pool, registry, score, shown
from lrr.stats import interval

# graph_expand is primary: the report's guards require it to have the highest
# recall@5 at every vault size. hybrid_rerank is the sweep.
TEXT_METHODS = ("graph_expand", "hybrid_rerank")
PRIMARY_METHOD = "graph_expand"
REACH_METRIC = f"shown_complete@{SHOWN_K}"
EMBEDDER = "bge-base"
SIZES = ("S", "L", "XL")
# The per-question fields a re-run must give back to count as reproducing.
FIELDS = ("docs", "recall@5", "complete@5", "mrr", "ndcg@10", "shown_recall@5",
          REACH_METRIC)


def passages_cached(corpus: str) -> bool:
    """Whether `lrr.embed.embed` would read this corpus's passage vectors from its
    cache rather than compute and write them (the key is the one it builds)."""
    texts = [c.text for c in chunk_documents(load_documents(corpus), *CHUNK)]
    key = hashlib.sha256("\x1f".join([EMBEDDER, EMBEDDERS[EMBEDDER][1], "", *texts])
                         .encode()).hexdigest()[:24]
    return (CACHE / f"{EMBEDDER}-{key}.npy").exists()


def load_index(corpus: str) -> Index:
    if not passages_cached(corpus):
        raise RuntimeError(f"{corpus}: passage embeddings are not in {CACHE}; building the "
                           "index would write there, which this follow-up does not do")
    return build_index(corpus, *CHUNK, EMBEDDER)


def rerun(index: Index, method: str, questions: list[dict], base: dict) -> list[dict]:
    """The answerable questions through one method, with the fields `run_retrieval.run`
    writes, after one untimed warm-up query as it does. Writes nothing itself."""
    retrieve = registry(index.corpus, EMBEDDER)[method]()
    answerable = [q for q in questions if q["evidence"]]
    retrieve(index, answerable[0]["question"])
    extra = {"chunk": list(CHUNK), "child": list(CHILD),
             "questions_sha": questions_sha(index.corpus)}
    rows = []
    for q in answerable:
        result = retrieve(index, q["question"])
        rows.append({**base, "corpus": index.corpus, "method": method,
                     "embedder": index.embedder, "id": q["id"], "type": q["type"],
                     "subtype": q["subtype"], "docs": result.docs, "seconds": result.seconds,
                     "context_tokens": sum(count_tokens(c) for c in result.contexts),
                     **score(result, q["evidence"]), **shown(method, result, q["evidence"]),
                     **pool(result, q["evidence"]),
                     **({"trace": result.trace} if result.trace else {}), **extra})
    return rows


def reproduction(corpus: str, method: str, published_rows: list[dict],
                 rerun_rows: list[dict]) -> dict:
    """`reproduce_row` over FIELDS, plus which fields differ on some question."""
    old = {r["id"]: r for r in published_rows}
    new = {r["id"]: r for r in rerun_rows}
    shared = old.keys() & new.keys()
    differing = [f for f in FIELDS if any(old[i].get(f) != new[i].get(f) for i in shared)]
    return {"corpus": corpus, "method": method,
            **reproduce_row(published_rows, rerun_rows, FIELDS), "fields_differing": differing}


def reach(route: str, gold_em: float | None, shown_complete: float) -> float:
    """What a router reaches on one question under a perfect writer and fallback."""
    if route == "sql" and gold_em is not None:
        return gold_em
    return shown_complete


def oracle_reach(gold_em: float | None, shown_complete: float) -> float:
    return max(gold_em or 0.0, shown_complete)


def ceiling_rows(size: str, method: str, retrieval_rows: list[dict],
                 gold_em: dict[str, float], groups: dict[str, int],
                 routes: dict[tuple[str, str], dict[str, bool]]) -> list[dict]:
    """One row per router (and the oracle) and answerable question of one size."""
    out = []
    for r in retrieval_rows:
        qid, shown_complete = r["id"], r[REACH_METRIC]
        gold = gold_em.get(qid)
        common = {"size": size, "method": method, "id": qid, "type": r["type"],
                  "gold_em": gold, REACH_METRIC: shown_complete,
                  "evidence_groups": groups[qid],
                  "oracle_reach": oracle_reach(gold, shown_complete)}
        for (router, setting), sent in routes.items():
            path = "sql" if sent[qid] else "text"
            out.append({**common, "router": router, "setting": setting, "route": path,
                        "reach": reach(path, gold, shown_complete)})
        out.append({**common, "router": "oracle", "setting": "max", "route": "best",
                    "reach": oracle_reach(gold, shown_complete)})
    return out


def _groups(rows: list[dict]) -> dict[tuple[str, str, str, str], list[dict]]:
    out: dict[tuple[str, str, str, str], list[dict]] = {}
    for r in rows:
        out.setdefault((r["size"], r["method"], r["router"], r["setting"]), []).append(r)
    return out


def ceiling_table(rows: list[dict]) -> list[dict]:
    """Mean reach with its Wilson interval, per size, method, router and setting."""
    out = []
    for (size, method, router, setting), mine in _groups(rows).items():
        cell = interval([float(r["reach"]) for r in mine])
        out.append({"size": size, "method": method, "router": router, "setting": setting,
                    "n": len(mine), "reach": round(cell.mean, 6),
                    "reach_low": round(cell.low, 6), "reach_high": round(cell.high, 6),
                    **same_code(mine)})
    return out


def ceiling_pairs(rows: list[dict]) -> list[dict]:
    """Each router against always_text on the same questions: the paired difference,
    how many questions differ, and how many of those have more than five evidence
    groups (out of reach of any five-context text path)."""
    groups = _groups(rows)
    out = []
    for (size, method, router, setting), mine in groups.items():
        if router == "always_text":
            continue
        base = next((part for key, part in groups.items()
                     if key[:3] == (size, method, "always_text")), None)
        if base is None:
            continue
        theirs = {r["id"]: r for r in base}
        both = [r for r in mine if r["id"] in theirs]
        paired = paired_row([float(r["reach"]) for r in both],
                            [float(theirs[r["id"]]["reach"]) for r in both])
        over = sum(1 for r in both if r["reach"] != theirs[r["id"]]["reach"]
                   and r["evidence_groups"] > SHOWN_K)
        out.append({"size": size, "method": method, "router": router, "setting": setting,
                    "against": "always_text", **paired, "over_five": over,
                    **same_code(both, base)})
    return out

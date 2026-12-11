"""Hand-made raw rows for the same_subject summary tests: real question ids, so the
question file classifies them, and scores chosen so every expected value can be
worked out by hand."""

from lrr.summary_checks import METRICS

V1 = {"code": "codeA", "commit": "c1", "chunk": [256, 32], "child": [64, 16],
      "questions_sha": "q1"}
# L015 is an opaque-id question (evidence Project Vluho, then INC-1083); F001 a factoid.
QUESTIONS = {"L015": ("link-following", "opaque/incident.detected_by"),
             "F001": ("factoid", "office")}
IDS = ("F001", "L015")


def rows(corpus: str, method: str, recall: dict[str, float], extra: dict | None = None,
         docs: dict[str, list[str]] | None = None) -> list[dict]:
    """One row per question id, every summary metric set to the question's recall@5."""
    out = []
    for qid in IDS:
        type_, subtype = QUESTIONS[qid]
        value = recall[qid]
        out.append({"corpus": corpus, "embedder": "bge-base", "method": method, "id": qid,
                    "type": type_, "subtype": subtype,
                    "docs": (docs or {}).get(qid, ["Project Vluho", "INC-1083"]),
                    "context_tokens": 10, **{m: value for m in METRICS},
                    **(extra or {}), **V1})
    return out


def retrieval(variant: str = "vault-mention-text-XL") -> list[dict]:
    """graph_expand 1 and 0, hybrid_rerank 0 and 0 on the variant (F001, L015); both 0
    on vault-XL. The lead is 0.5 on the variant and 0 on vault-XL."""
    ge = {"F001": 1.0, "L015": 0.0}
    zero = {"F001": 0.0, "L015": 0.0}
    seeds = {"trace": {"seeds": ["Project Vluho"], "linked": [], "pool": ["Aside 00001"],
                       "candidates": 1}, "pool_recall": 0.0, "seed_recall": 0.5,
             "linked_recall": 0.5, "pool_chunks": 1}
    pool = {"trace": {"pool": ["INC-1083"], "candidates": 1}, "pool_recall": 0.5,
            "pool_chunks": 1}
    return [*rows(variant, "graph_expand", ge, seeds,
                  {"F001": ["Aside 00001", "Kofi Delacroix"], "L015": ["Aside 00002"]}),
            *rows(variant, "hybrid_rerank", zero, pool),
            *rows("vault-XL", "graph_expand", zero, seeds),
            *rows("vault-XL", "hybrid_rerank", zero, pool)]

"""The measured figures the report page shows, read from results/ and nowhere else.

Tables and charts are drawn from this dictionary, and sentences take their measured
figures from it through `Lookup`. Counts that describe the design (rounds, builds,
resamples) are written in the templates and are not covered by that check.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from lrr import musique
from lrr.corpus import ROOT, load_questions
from lrr.metrics import fold_text, squad_normalise
from lrr.prices import PRICES
from lrr.report.two_note import two_note

SUMMARY = ROOT / "results" / "summary"
TABLES = ("retrieval", "retrieval_vs_dense", "retrieval_pairs", "retrieval_conditions",
          "retrieval_contrasts", "retrieval_latency", "bench_vectors", "bench_lexical",
          "bench_graph", "ann_probe", "index_build", "generation", "generation_vs_dense",
          "generation_pairs", "generation_evidence", "generation_hops",
          "costs", "ragas", "judge_agreement", "judge_vs_exact_match")
# Tables whose rows say which code wrote them.
STAMPED = ("retrieval", "retrieval_vs_dense", "retrieval_pairs", "retrieval_conditions",
           "retrieval_contrasts", "retrieval_latency", "bench_vectors", "bench_lexical",
           "bench_graph", "ann_probe", "index_build", "generation", "two_note")
LABELS = {
    "closed_book": "No retrieval (closed book)", "long_context": "Whole corpus in the prompt",
    "bm25": "BM25 keyword", "dense": "Dense vectors (naive RAG)", "hybrid": "Hybrid BM25 + dense",
    "hybrid_rerank": "Hybrid + reranker",
    "hybrid_rerank_p80": "Hybrid + reranker, 80 candidates",
    "parent_doc": "Parent document (small-to-big)",
    "hyde": "HyDE query rewriting", "multi_query": "Multi-query rewriting",
    "graph_expand": "Link-graph expansion", "graph_expand_outlinks": "Link expansion, outlinks only",
    "graph_ppr": "Personalised PageRank on links", "kg_rag": "Knowledge-graph RAG (LLM-built)",
    "agentic_search": "Agent, search + read tools (MCP)",
    "agentic_vault": "Agent, all vault tools (MCP)",
    "agentic_hybrid": "Agent over hybrid search", "text2sql": "Text-to-SQL on frontmatter",
    "factoid": "Factoid", "multi-hop": "Multi-hop", "cross-note": "Cross-note",
    "link-following": "Link-following", "unanswerable": "Unanswerable", "all": "All questions",
    "link-following/backlink": "Backlink", "link-following/opaque": "Opaque id",
    "link-following/alias": "Alias",
    "answerable": "All answerable", "2hop": "Two hops", "3hop": "Three hops",
    "4hop": "Four hops",
    "numpy": "NumPy matrix (in memory)", "sqlite-vec": "sqlite-vec", "lancedb": "LanceDB, no index",
    "lancedb-hnsw": "LanceDB IVF_HNSW_SQ", "qdrant": "Qdrant, default collection",
    "qdrant-hnsw": "Qdrant, every segment indexed", "qdrant-hnsw-1seg": "Qdrant, one segment requested",
    "pgvector": "pgvector, no index", "pgvector-hnsw": "pgvector HNSW (m 16)",
    "pgvector-hnsw-m32": "pgvector HNSW (m 32)", "sqlite-fts5": "SQLite FTS5",
    "postgres-fts": "Postgres full-text search", "markdown+dict": "Markdown files + Python dict",
    "sqlite-edges": "SQLite edge table", "neo4j": "Neo4j",
    "vault-S": "Vault S", "vault-L": "Vault L", "vault-XL": "Vault XL", "musique": "MuSiQue slice",
    "questions": "Questions", "held-out chunks": "Chunks held out of the index",
    "in-index chunks": "Chunks in the index",
}

# Names that fit where two methods share one axis label ("A against B").
SHORT = {
    "bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid + reranker",
    "hybrid_rerank_p80": "Reranker, pool of 80", "parent_doc": "Parent document",
    "graph_expand": "Link expansion", "graph_expand_outlinks": "Expansion, outlinks",
    "graph_ppr": "PageRank on links",
}


NEXT = "next_"  # results/summary/next_<slug>__<table>.csv, written by lrr.next


def next_tables(summary: Path) -> dict[str, list[dict]]:
    """The follow-up experiments' tables, under the names of their files. They are read
    by what is on disk, because a follow-up that has not run has no table; a section
    asks `has_table` before it quotes one."""
    return {path.stem: read_table(path) for path in sorted(summary.glob(f"{NEXT}*.csv"))}


def stamped(data: dict) -> tuple[str, ...]:
    """Every table whose rows say which code wrote them: the fixed ones and each
    follow-up table that is present."""
    return (*STAMPED, *data.get("next_tables", ()))


def typed(value: str) -> float | int | bool | str | None:
    """CSV cells back to numbers and booleans; an empty cell is a missing value, not
    a zero."""
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


# Columns that identify what wrote a row. They are hashes, so they stay text even
# when one happens to consist of digits.
TEXT_COLUMNS = frozenset({"code", "commit", "questions_sha"})


def read_table(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: (v or None) if k in TEXT_COLUMNS else typed(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def load(results: Path | None = None) -> dict:
    """Everything the page shows. `results` is another results folder (a copy, or a
    draft), with the same `summary/` and `environment.json` inside."""
    summary = SUMMARY if results is None else results / "summary"
    data: dict = {name: read_table(summary / f"{name}.csv") for name in TABLES}
    followups = next_tables(summary)
    data |= followups
    data["next_tables"] = sorted(followups)
    environment = (ROOT / "results" if results is None else results) / "environment.json"
    data["environment"] = json.loads(environment.read_text()) if environment.exists() else {}
    data["corpora"] = corpora(data["index_build"])
    raw = (ROOT / "results" if results is None else results) / "raw" / "retrieval"
    data["two_note"] = two_note(raw, load_questions("vault-S"))
    data["question_counts"] = question_counts()
    data["musique_source"] = {"repo": musique.REPO, "revision": musique.REVISION,
                              "file": musique.FILE}
    data["prices"] = [{"model": model, "input": price.input, "output": price.output,
                       "cached_input": price.cached_input, "long_from": price.long_from,
                       "long_factor": price.long_factor} for model, price in PRICES.items()]
    data["code_versions"] = code_versions(data)
    data["unstamped"] = unstamped(data)
    data["labels"] = LABELS
    data["short"] = SHORT
    return data


NO_VERSION = frozenset({"", "unknown", "unrecorded"})  # what the writers put for no code


def codes_of(row: dict) -> list[str]:
    """The entries of a row's code cell; several are joined with "|" (a comparison of
    two files, or an arm whose repeats were written by two versions)."""
    return str(row.get("code") or "").split("|")


def code_versions(data: dict) -> list[dict]:
    """The code versions that wrote the result tables, each with the tables it wrote."""
    found: dict[str, set[str]] = {}
    for table in stamped(data):
        for row in data.get(table, []):
            for code in codes_of(row):
                if code not in NO_VERSION:
                    found.setdefault(code, set()).add(table)
    return [{"code": code, "tables": sorted(tables), "dirty": "+dirty" in code}
            for code, tables in sorted(found.items())]


def unstamped(data: dict) -> list[str]:
    """Result tables with a row that names no code version, or names one in part."""
    return [table for table in stamped(data)
            if any(code in NO_VERSION for row in data.get(table, []) for code in codes_of(row))]


def corpora(index_build: list[dict]) -> list[dict]:
    """Size of each corpus, taken from what the index build counted."""
    steps = {(r["corpus"], r["name"]): r for r in index_build
             if r["kind"] == "step" and r["embedder"] == "bge-base"}
    names = dict.fromkeys(corpus for corpus, _ in steps)
    return [{"corpus": name, "notes": steps[name, "read"]["items"], "tokens": vault_tokens(name),
             "megabytes": round(steps[name, "read"]["bytes"] / 1e6, 2),
             "chunks": steps[name, "chunk"]["items"],
             "small_chunks": steps[name, "chunk_small"]["items"],
             # only a vault has links; the public set's row leaves the cell empty
             "links": steps.get((name, "link_graph"), {}).get("items")} for name in names]


def question_counts() -> list[dict]:
    """How many questions of each kind each set has, how many of them a query over
    frontmatter and links could answer, and how many need more than five notes. Link-following questions are also counted by
    family (`link-following/backlink`, `/opaque`, `/alias`), the name the retrieval
    summaries use for them."""
    out = []
    for name, corpus in (("vault", "vault-S"), ("musique", "musique")):
        questions = load_questions(corpus)
        kinds = dict.fromkeys(k for q in questions for k in kinds_of(name, q))
        for kind in ("all", *kinds):
            part = [q for q in questions if kind == "all" or kind in kinds_of(name, q)]
            out.append({"set": name, "questions": kind, "n": len(part),
                        "with_evidence": sum(bool(q["evidence"]) for q in part),
                        # more evidence groups than five: complete@5 can never be 1
                        "over_five": sum(len(q["evidence"]) > 5 for q in part),
                        # a reference answer with an accent or a Unicode dash
                        "folded": sum(any(fold_text(a) != a for a in q["answer"]) for q in part),
                        "alias_in_question": sum(map(echoes_question, part)),
                        "sql_friendly": sum(q["sql_friendly"] is True for q in part)})
    return out


def echoes_question(question: dict) -> bool:
    """True when one of the reference answers consists only of words the question
    itself contains, compared the way span answers are compared."""
    asked = set(squad_normalise(question["question"]).split())
    answers = (squad_normalise(a).split() for a in question["answer"])
    return any(words and set(words) <= asked for words in answers)


def kinds_of(name: str, question: dict) -> tuple[str, ...]:
    """The groups one question is counted in."""
    if name == "musique":
        return (question["subtype"],)
    if question["type"] == "link-following":
        return ("link-following", f"link-following/{question['subtype'].split('/')[0]}")
    return (question["type"],)


def vault_tokens(corpus: str) -> int | None:
    """Token count the vault generator recorded (o200k_base), when the corpus is a vault."""
    manifest = ROOT / "data" / "vault" / corpus.removeprefix("vault-") / "MANIFEST.json"
    return json.loads(manifest.read_text())["tokens_o200k"] if manifest.exists() else None


class Lookup:
    """`pick(table, column, **where)` returns the one matching value and fails loudly
    when no row or more than one row matches, so a sentence cannot quote a number
    that the results no longer contain."""

    def __init__(self, data: dict) -> None:
        self.data = data

    def rows(self, table: str, **where: object) -> list[dict]:
        return [r for r in self.data[table] if all(r.get(k) == v for k, v in where.items())]

    def pick(self, table: str, column: str, **where: object) -> float:
        found = self.rows(table, **where)
        if len(found) != 1:
            raise LookupError(f"{table} {where}: {len(found)} rows, expected exactly one")
        value = found[0][column]
        if value is None:
            raise LookupError(f"{table} {where}: {column} is empty")
        return value

    def has(self, table: str, **where: object) -> bool:
        return bool(self.rows(table, **where))

    def has_table(self, table: str) -> bool:
        """True when the table was read and has rows. A follow-up table exists only
        once its experiment has run, so its section asks this before `pick`."""
        return bool(self.data.get(table))

"""What has to be built before a method can answer, and what each part costs.

    python -m lrr.index_stats --corpus vault-S --repeats 3

Each step is timed on its own, so a method's build cost is the sum of the steps
it needs (`NEEDS`). Embedding runs without the disk cache, after one throwaway
call that loads the model, so the time is the model's work and nothing else.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from lrr.arms.text2sql import build_db
from lrr.corpus import ROOT, chunk_documents, load_documents
from lrr.embed import timed_embed
from lrr.retrieval.index import build_fts
from lrr.retrieval.provenance import stamp, versions
from lrr.store import append_row
from lrr.vault.parse import load_vault

OUT = ROOT / "results" / "raw" / "index"
CHUNK = (256, 32)
CHILD = (64, 16)
BASE = ("read", "chunk")
NEEDS = {
    "closed_book": (), "long_context": ("read",),
    "bm25": (*BASE, "keyword_index"), "dense": (*BASE, "embed"),
    "hybrid": (*BASE, "embed", "keyword_index"),
    "hybrid_rerank": (*BASE, "embed", "keyword_index"),
    "hybrid_rerank_p80": (*BASE, "embed", "keyword_index"),
    "hyde": (*BASE, "embed", "keyword_index"),
    "multi_query": (*BASE, "embed", "keyword_index"),
    # Searches only the small chunks' vectors, then hands over the parents' text.
    "parent_doc": ("read", "chunk_small", "embed_small"),
    "graph_expand": (*BASE, "embed", "keyword_index", "link_graph"),
    "graph_expand_outlinks": (*BASE, "embed", "keyword_index", "link_graph"),
    "graph_ppr": (*BASE, "embed", "keyword_index", "link_graph"),
    "agentic_hybrid": (*BASE, "embed", "keyword_index"),
    "text2sql": ("link_graph", "sql_tables"),
}


def timed[T](work: Callable[[], T]) -> tuple[T, float]:
    start = time.perf_counter()
    result = work()
    return result, time.perf_counter() - start


def measure(corpus: str, embedder: str, repeat: int) -> list[dict]:
    rows: list[dict] = []
    # Read per repeat: an edit to src/ during the run then shows as a second code
    # version, which the summary refuses.
    made = versions()

    def add(step: str, seconds: float, items: int, size: int = 0) -> None:
        rows.append({"corpus": corpus, "embedder": embedder, "step": step, "repeat": repeat,
                     "seconds": round(seconds, 4), "items": items, "bytes": size,
                     **made, **stamp()})

    docs, seconds = timed(lambda: load_documents(corpus))
    add("read", seconds, len(docs), sum(len(t.encode()) for t in docs.values()))
    chunks, seconds = timed(lambda: chunk_documents(docs, *CHUNK))
    add("chunk", seconds, len(chunks))
    small, seconds = timed(lambda: chunk_documents(docs, *CHILD))
    add("chunk_small", seconds, len(small))
    vectors, seconds = timed_embed([c.text for c in chunks], embedder)
    add("embed", seconds, len(chunks), vectors.nbytes)
    vectors, seconds = timed_embed([c.text for c in small], embedder)
    add("embed_small", seconds, len(small), vectors.nbytes)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "chunks.db"
        db, seconds = timed(lambda: build_fts(chunks, str(path)))
        db.close()
        add("keyword_index", seconds, len(chunks), path.stat().st_size)
    if corpus.startswith("vault-"):
        root = ROOT / "data" / "vault" / corpus.removeprefix("vault-")
        vault, seconds = timed(lambda: load_vault(root))
        add("link_graph", seconds, sum(len(n.links) for n in vault.notes.values()))
        _, seconds = timed(lambda: build_db(vault))
        add("sql_tables", seconds, len(vault.notes))
    return rows


def run(corpus: str, embedder: str, repeats: int) -> Path:
    path = OUT / f"{corpus}__{embedder}.jsonl"
    path.unlink(missing_ok=True)
    timed_embed(["warm up"], embedder)  # loads the model; not part of any measurement
    for repeat in range(repeats):
        for row in measure(corpus, embedder, repeat):
            append_row(path, row)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--embedder", default="bge-base")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(run(args.corpus, args.embedder, args.repeats))


if __name__ == "__main__":
    main()

"""Knowledge-graph RAG: an LLM turns every chunk into triples once, and questions
are answered from the facts around the entities they name.

This is the "local search" half of GraphRAG (Edge et al., 2024): entities, their
relations, and the passages those came from. It does not build community
summaries, which GraphRAG uses for corpus-wide questions; none are asked here.

The arm refuses a graph that does not cover every chunk of the index it runs on:
a graph built from part of the corpus answers from part of the corpus, and its
scores would be reported as the method's. Every triple row stores the id of the
chunk it came from, and a row whose id is not the index's chunk at that position
was built for another chunking and is refused too.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
from pydantic import BaseModel, Field

from lrr.arms.base import Bench, Outcome
from lrr.arms.simple import _answer
from lrr.corpus import ROOT
from lrr.embed import embed
from lrr.llm import Call, chat, record
from lrr.prompts import KG_EXTRACT
from lrr.retrieval.index import Index
from lrr.retrieval.methods import Retrieved, show
from lrr.store import append_row, read_rows

OUT = ROOT / "results" / "raw" / "kg"
NEAR = 40  # triples kept that touch an entity named in the question
FAR = 20  # triples kept one step further out, the most similar to the question
PASSAGES = 3
MIN_NAME = 4  # shorter names ("HR", "Bob", "Q3") match too much prose to link on
# Names kept when more match. Questions name a note and perhaps a date or a team
# (the vault questions read for this change name one to three such things), so
# four keeps all of them in the ordinary case. Past four, the extra matches are
# mostly generic nodes ("team", "office", a year) whose many facts would take the
# NEAR budget: the rarest names (fewest facts) are kept, and with four the 40 NEAR
# facts still give each one ten on average.
MAX_LINKED = 4
SHOW_MISSING = 10  # chunk positions listed in the refusal


class Triple(BaseModel):
    subject: str = Field(description="Name exactly as written")
    relation: str = Field(description="Short snake_case verb phrase")
    object: str = Field(description="Name, date or amount exactly as written")


class Extraction(BaseModel):
    triples: list[Triple]


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    object: str
    chunk: int

    @property
    def text(self) -> str:
        return f"({self.subject}) -[{self.relation}]-> ({self.object})"


def triples_path(corpus: str) -> Path:
    return OUT / f"{corpus}__triples.jsonl"


def parsed_rows(index: Index, rows: list[dict]) -> dict[int, dict]:
    """The first parsed row of each chunk, by position. A row stored for a chunk id
    that is not the index's chunk at that position raises: the file was built for
    another chunking or another corpus, and its facts would point at wrong passages."""
    kept: dict[int, dict] = {}
    for row in rows:
        if row.get("error"):
            continue
        i, stored = row["chunk"], row.get("id")
        if i >= len(index.chunks):
            raise RuntimeError(f"{triples_path(index.corpus)}: chunk {i} is stored as {stored} "
                               f"but the index has {len(index.chunks)} chunks; rebuild the graph")
        if stored != index.chunks[i].id:
            raise RuntimeError(f"{triples_path(index.corpus)}: chunk {i} is stored as {stored} "
                               f"but the index has {index.chunks[i].id}; rebuild the graph")
        kept.setdefault(i, row)
    return kept


@dataclass(frozen=True)
class Coverage:
    covered: int
    chunks: int
    missing: tuple[int, ...]

    @property
    def partial(self) -> bool:
        return self.covered < self.chunks

    def trace(self) -> dict:
        return {"partial": self.partial, "chunks_covered": self.covered, "chunks": self.chunks}


async def extract(index: Index, max_usd: float, concurrency: int = 6, limit: int = 0) -> dict:
    """Extract triples for every chunk not done yet (the first `limit` chunks if
    given). Returns what it cost. The index is never cut: the rows already stored
    are checked against all of it."""
    path = triples_path(index.corpus)
    done = set(parsed_rows(index, read_rows(path)))
    model = chat().with_structured_output(Extraction, include_raw=True)
    gate = asyncio.Semaphore(concurrency)
    spent = {"usd": 0.0, "chunks": 0, "errors": 0}

    async def one(i: int) -> None:
        async with gate:
            if spent["usd"] >= max_usd:
                return
            chunk = index.chunks[i]
            start = time.perf_counter()
            try:
                result = cast(dict, await model.ainvoke(
                    [("system", KG_EXTRACT), ("human", f"[{chunk.doc}]\n{chunk.text}")]))
            except Exception as error:  # noqa: BLE001 - recorded and counted
                spent["errors"] += 1
                append_row(path, {"chunk": i, "error": f"{type(error).__name__}: {error}"[:300]})
                return
            call: Call = record(result["raw"], "kg_extract", time.perf_counter() - start)
            parsed: Extraction | None = result.get("parsed")
            spent["usd"] += call.usd
            paid = {"chunk": i, "id": chunk.id, "call": asdict(call), "usd": call.usd}
            if parsed is None:  # paid for, but no triples: an error row, so a rerun retries it
                spent["errors"] += 1
                failure = result.get("parsing_error")
                reason = f"{type(failure).__name__}: {failure}" if failure else "nothing parsed"
                append_row(path, {**paid, "error": f"parse failure: {reason}"[:300]})
                return
            spent["chunks"] += 1
            append_row(path, {**paid, "triples": [t.model_dump() for t in parsed.triples]})

    todo = range(len(index.chunks))[: limit or None]
    await asyncio.gather(*(one(i) for i in todo if i not in done))
    return spent


def name_pattern(name: str) -> re.Pattern[str]:
    """A name as a whole word or phrase: not inside a longer word ("team" in
    "steam"), and not inside a longer number ("2023" in "120231" or "2023.5")."""
    return re.compile(rf"(?<!\w)(?<!\d[.,]){re.escape(name)}(?!\w)(?![.,]\d)")


class Graph:
    """Triples in memory, with the lookups the arm needs."""

    def __init__(self, index: Index) -> None:
        rows = parsed_rows(index, read_rows(triples_path(index.corpus)))
        self.facts = [Fact(t["subject"].strip(), t["relation"].strip(), t["object"].strip(),
                           i) for i, r in sorted(rows.items()) for t in r["triples"]]
        self.by_entity: dict[str, list[int]] = {}
        for n, fact in enumerate(self.facts):
            for name in dict.fromkeys((fact.subject.casefold(), fact.object.casefold())):
                self.by_entity.setdefault(name, []).append(n)
        # Longest first, so that a phrase claims its words before a shorter name can.
        self.patterns = {name: name_pattern(name) for name in
                         sorted(self.by_entity, key=lambda e: (-len(e), e)) if len(name) >= MIN_NAME}
        self.vectors = embed([f.text for f in self.facts], index.embedder)
        self.coverage = Coverage(len(rows), len(index.chunks),
                                 tuple(i for i in range(len(index.chunks)) if i not in rows))

    def matched(self, question: str) -> list[str]:
        """Every entity named in the question as a whole word or phrase, longest
        first. A name inside the words of a longer one already matched does not
        count there ("team" inside "platform team")."""
        low = question.casefold()
        taken: list[tuple[int, int]] = []
        found: list[str] = []
        for name, pattern in self.patterns.items():
            spans = [m.span() for m in pattern.finditer(low)]
            free = [s for s in spans if not any(s[0] < e and b < s[1] for b, e in taken)]
            if free:
                found.append(name)
                taken += free
        return found

    def rarest(self, names: list[str]) -> list[str]:
        """The MAX_LINKED names with the fewest facts, rarest first (see MAX_LINKED)."""
        return sorted(names, key=lambda n: (len(self.by_entity[n]), -len(n), n))[:MAX_LINKED]

    def linked(self, question: str) -> list[str]:
        return self.rarest(self.matched(question))

    def around(self, entities: list[str], query: np.ndarray) -> list[int]:
        near = list(dict.fromkeys(n for e in entities for n in self.by_entity[e]))
        if not near:  # no entity recognised: fall back to the most similar facts
            order = np.argsort(-(self.vectors @ query), kind="stable")
            return [int(i) for i in order[:NEAR]]
        near = sorted(near, key=lambda n: -float(self.vectors[n] @ query))[:NEAR]
        next_names = {x.casefold() for n in near for x in (self.facts[n].subject,
                                                        self.facts[n].object)} - set(entities)
        far = {n for name in next_names for n in self.by_entity.get(name, [])} - set(near)
        ranked = sorted(far, key=lambda n: -float(self.vectors[n] @ query))[:FAR]
        return [*near, *ranked]


def refuse_partial(index: Index, coverage: Coverage) -> None:
    shown = ", ".join(str(i) for i in coverage.missing[:SHOW_MISSING])
    more = ", ..." if len(coverage.missing) > SHOW_MISSING else ""
    raise RuntimeError(
        f"the knowledge graph for {index.corpus} covers {coverage.covered} of "
        f"{coverage.chunks} chunks (missing: {shown}{more}). Finish it with "
        f"`python -m lrr.arms.kg --corpus {index.corpus} --max-usd <cap>`; a partial "
        "graph runs only with --partial-graph, which is meant for the pilot")


def make_kg_rag(index: Index, allow_partial: bool = False):
    """The arm, on a graph that covers every chunk, or on part of one if allowed;
    every row's trace carries the coverage, so a partial run cannot pass as whole."""
    graph = Graph(index)
    if not graph.facts:
        raise RuntimeError("no triples yet: run `python -m lrr.arms.kg --corpus <corpus> --max-usd <cap>` first")
    if graph.coverage.partial and not allow_partial:
        refuse_partial(index, graph.coverage)

    async def kg_rag(bench: Bench, q: dict) -> Outcome:
        async with bench.local:
            start = time.perf_counter()
            query = embed([q["question"]], index.embedder, query=True, cache=False)[0]
            matched = graph.matched(q["question"])
            entities = graph.rarest(matched)
            picked = graph.around(entities, query)
            weight: dict[int, float] = {}
            for rank, n in enumerate(picked):
                chunk = graph.facts[n].chunk
                weight[chunk] = weight.get(chunk, 0.0) + 1.0 / (1 + rank)
            chunks = sorted(weight, key=lambda c: -weight[c])
            lines = [f"{graph.facts[n].text}  [from: {index.chunks[graph.facts[n].chunk].doc}]"
                     for n in picked]
            contexts = ["Facts from the knowledge graph:\n" + "\n".join(lines),
                        *show(index, chunks[:PASSAGES])]
            docs = list(dict.fromkeys(index.chunks[c].doc for c in chunks))[:10]
            found = Retrieved(docs, contexts, time.perf_counter() - start, trace={
                "entities": entities, "entities_dropped": [m for m in matched
                                                           if m not in entities],
                "facts": len(picked), "graph": graph.coverage.trace()})
        return await _answer(bench, q, found, [])

    return kg_rag


def build_cost(corpus: str) -> dict:
    """What building the graph cost: every paid extraction call, parse failures
    included, and the chunks that have parsed triples. For the cost summary."""
    rows = read_rows(triples_path(corpus))
    calls = [r["call"] for r in rows if "call" in r]
    return {"usd": sum(c["usd"] for c in calls), "calls": len(calls),
            "chunks": len({r["chunk"] for r in rows if not r.get("error")})}


def stats(corpus: str) -> dict:
    rows = [r for r in read_rows(triples_path(corpus)) if not r.get("error")]
    calls = [r["call"] for r in rows]
    return {"chunks": len(rows), "triples": sum(len(r["triples"]) for r in rows),
            "usd": sum(c["usd"] for c in calls), "seconds": sum(c["seconds"] for c in calls),
            "input_tokens": sum(c["fresh_input"] + c["cache_read"] + c["cache_write"]
                                for c in calls),
            "output_tokens": sum(c["output"] for c in calls)}


if __name__ == "__main__":
    import argparse

    from lrr.retrieval.index import build_index

    parser = argparse.ArgumentParser(description="Build the knowledge graph for a corpus.")
    parser.add_argument("--corpus", default="vault-S")
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N chunks")
    args = parser.parse_args()
    built = build_index(args.corpus, 256, 32)
    print(asyncio.run(extract(built, args.max_usd, limit=args.limit)))
    print(json.dumps(stats(args.corpus)))

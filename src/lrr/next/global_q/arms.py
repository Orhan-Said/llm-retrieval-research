"""The shared map-reduce step and the arms built on it.

Map-reduce, used by four arms: texts are packed next-fit, in the order given, into
batches of at most MAP_BATCH_TOKENS (a text is never split; one over the limit goes
alone). One map call per batch, at most MAP_CONCURRENCY at once, returns scored points.
Points scored 0 are dropped; the rest are sorted by score (ties by batch, then
position) and kept while they fit in the reduce context; one call answers from them.
With no point left the arm answers NOT_FOUND without a call. The trace keeps every
point, so the reduce step can be re-run alone (`rereduce`).

Arms (the order a question's texts come in is a seeded shuffle of the question id and
the repeat, so repeats differ the way the build does):
  community   the summaries of one level, target and set (`make_community_arm`)
  source      the C1 communities' raw text, the GraphRAG paper's "TS" condition
  bm25        BM25 chunks in rank order, as many batches as the community arm packs
"""

from __future__ import annotations

import asyncio
import random
import time

from lrr.arms.base import Arm, Bench, Outcome
from lrr.corpus import count_tokens
from lrr.llm import Call, ask
from lrr.next.global_q import communities
from lrr.next.global_q.prompts import (
    Point,
    map_messages,
    parse_points,
    reduce_messages,
)
from lrr.next.global_q.settings import (
    CHUNKS_PER_BATCH,
    MAP_BATCH_TOKENS,
    MAP_CONCURRENCY,
    REDUCE_TOKENS,
    SEED,
    SUMMARY_TARGET,
)
from lrr.next.global_q.summaries import summaries_sha
from lrr.retrieval import methods

NOT_FOUND = "ANSWER: NOT_FOUND"


def pack(sizes: list[int], limit: int) -> list[list[int]]:
    """Next-fit: indexes of `sizes` in order, a new batch whenever the next would not fit."""
    batches: list[list[int]] = []
    used = 0
    for i, size in enumerate(sizes):
        if batches and used + size <= limit:
            batches[-1].append(i)
            used += size
        else:
            batches.append([i])
            used = size
    return batches


def batches_for(communities_c1: int) -> int:
    """The batches the primary community arm packs at its nominal summary size."""
    return len(pack([SUMMARY_TARGET] * communities_c1, MAP_BATCH_TOKENS))


def bm25_batches(corpus: str) -> int:
    """B of the budget-matched BM25 arm, fixed from the stored partition."""
    return batches_for(len(communities.load(corpus, "C1")))


def shuffled[T](texts: list[T], qid: str, repeat: int) -> list[T]:
    """The texts in the seeded order of one question and repeat. The permutation depends
    only on the number of texts, so `costs` can shuffle their sizes the same way."""
    order = list(texts)
    random.Random(f"{SEED}:{qid}:{repeat}").shuffle(order)
    return order


def _keep(points: list[tuple[int, int, int, str]], cap: int) -> tuple[list[Point], int, int]:
    """The points that fit in `cap` tokens, best first, and the tokens kept and dropped."""
    ranked = sorted((p for p in points if p[0] > 0), key=lambda p: (-p[0], p[1], p[2]))
    kept: list[Point] = []
    used = dropped = 0
    for score, _, _, text in ranked:
        size = count_tokens(text)
        if not dropped and used + size <= cap:
            kept.append((score, text))
            used += size
        else:
            dropped += size
    return kept, used, dropped


async def _reduce(question: str, points: list[tuple[int, int, int, str]], cap: int
                  ) -> tuple[str, list[Call], dict]:
    kept, used, dropped = _keep(points, cap)
    trace = {"points_total": len(points), "points_kept": len(kept), "point_tokens": used,
             "point_tokens_dropped": dropped, "reduce_cap": cap}
    if not kept:
        return NOT_FOUND, [], trace
    reply, call = await ask(reduce_messages(question, kept), "answer")
    return reply, [call], trace


async def map_reduce(question: str, texts: list[str], reduce_cap: int = REDUCE_TOKENS
                     ) -> tuple[str, list[Call], dict]:
    """The reply, every call made, and the trace of one map-reduce answer."""
    sizes = [count_tokens(text) for text in texts]
    batches = pack(sizes, MAP_BATCH_TOKENS)
    gate = asyncio.Semaphore(MAP_CONCURRENCY)

    async def one(batch: list[int]) -> tuple[str, Call]:
        async with gate:
            return await ask(map_messages(question, "\n\n".join(texts[i] for i in batch)),
                             "map")

    # Every map call is waited for, also when one fails: the others are paid for, and
    # their calls must reach the question's recorder before its row is written, or the
    # stage cap would not count them.
    settled = await asyncio.gather(*(one(batch) for batch in batches),
                                   return_exceptions=True)
    failures = [item for item in settled if isinstance(item, BaseException)]
    if failures:
        raise failures[0]
    replies = [item for item in settled if not isinstance(item, BaseException)]
    points: list[tuple[int, int, int, str]] = []
    malformed = 0
    for b, (reply, _) in enumerate(replies):
        found, bad = parse_points(reply)
        malformed += bad
        points += [(score, b, position, text) for position, (score, text) in enumerate(found)]
    answer, calls, trace = await _reduce(question, points, reduce_cap)
    trace |= {"batches": len(batches), "batch_tokens": [sum(sizes[i] for i in b)
                                                        for b in batches],
              "batch_members": batches, "map_malformed": malformed,
              "points": [list(p) for p in points]}
    return answer, [call for _, call in replies] + calls, trace


async def rereduce(question: str, points: list[list], cap: int
                   ) -> tuple[str, list[Call], dict]:
    """The reduce call alone, from the points a trace stored: [score, batch, position,
    text] each, ranked again as the map-reduce step ranks them."""
    stored = [(int(score), int(batch), int(position), str(text))
              for score, batch, position, text in points]
    return await _reduce(question, stored, cap)


def _outcome(reply: str, calls: list[Call], trace: dict, texts: list[str], start: float,
             docs: list[str] | None = None, extra: dict | None = None) -> Outcome:
    return Outcome(reply, contexts=texts, docs=docs or [], calls=calls,
                   retrieval_s=time.perf_counter() - start, trace=trace | (extra or {}),
                   ranked=docs is not None)


def make_community_arm(summaries: list[dict], repeat: int) -> Arm:
    """Global search over one summary set (rows of `summaries.load_set`)."""
    texts = [row["summary"] for row in summaries]
    first = summaries[0]
    extra = {"level": first["level"], "target": first["target"], "set": first["set"],
             "partition_sha": first["partition_sha"],
             "summaries_sha": summaries_sha(summaries), "summaries_code": first["code"]}

    async def arm(_bench: Bench, q: dict) -> Outcome:
        start = time.perf_counter()
        order = shuffled(texts, q["id"], repeat)
        reply, calls, trace = await map_reduce(q["question"], order)
        return _outcome(reply, calls, trace, order, start, extra=extra)

    return arm


def make_source_arm(texts: list[str], repeat: int, partition_sha: str) -> Arm:
    """Map-reduce over the C1 communities' raw text, laid out as `corpus_text` does."""
    extra = {"level": "source", "target": None, "set": None, "partition_sha": partition_sha}

    async def arm(_bench: Bench, q: dict) -> Outcome:
        start = time.perf_counter()
        order = shuffled(texts, q["id"], repeat)
        reply, calls, trace = await map_reduce(q["question"], order)
        return _outcome(reply, calls, trace, order, start, extra=extra)

    return arm


def make_bm25_arm(batches: int) -> Arm:
    """BM25 over the 256-token chunks (`Index.bm25`), `batches * CHUNKS_PER_BATCH`
    chunks requested, laid out as `methods.show` does, packed next-fit in rank order,
    and the first `batches` batches kept."""

    async def arm(bench: Bench, q: dict) -> Outcome:
        start = time.perf_counter()
        index = bench.index
        hits = [i for i, _ in index.bm25(q["question"], batches * CHUNKS_PER_BATCH)]
        shown = methods.show(index, hits)
        kept = [i for batch in pack([count_tokens(t) for t in shown], MAP_BATCH_TOKENS)
                [:batches] for i in batch]
        texts = [shown[i] for i in kept]
        reply, calls, trace = await map_reduce(q["question"], texts)
        docs = methods.ranked_docs(index, [hits[i] for i in kept])
        return _outcome(reply, calls, trace, texts, start, docs=docs,
                        extra={"level": "bm25", "target": None, "set": None,
                               "requested": batches * CHUNKS_PER_BATCH,
                               "chunks": len(kept), "batches_allowed": batches})

    return arm

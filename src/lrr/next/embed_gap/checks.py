"""Checks that must hold before any number of embed_gap is read.

No variant may move a chunk boundary or truncate a text; no text may contain the
separator of the cache key; the Q0 vectors made inside and outside the methods must
agree; cached vectors must agree with a fresh embedding of a seeded sample (the key
names neither device nor library versions); and the probe's split must be the
published one. Each check is a row with the measured value and `passed`.

The cache check needs a file from before this run: a variant with no cache file would
be compared with a fresh embedding of itself, which always agrees. Such a row has
`passed` None (not checked), and with `write` the file is written for the later steps.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence

from lrr.corpus import chunk_documents, load_documents, load_questions
from lrr.next.embed_gap import stores
from lrr.next.embed_gap.probe import QUESTION_FILE, split_hashes
from lrr.next.embed_gap.settings import (
    CACHE_MIN_COS,
    CHECK_COUNT,
    CHECK_SEED,
    CHUNK,
    E5,
    EMBEDDER,
    MAX_WORDPIECE,
    NOINST_MIN_COS,
    PASSAGE_MODEL,
    PROBE_COUNT,
)
from lrr.next.embed_gap.vectors import (
    cache_file,
    check_cache,
    check_lengths,
    check_noinst,
    embed_cached,
    passage_texts,
    wordpiece_counter,
)

PUBLISHED_HASHES = ("52f458c75ac24e1a", "01851a49f0c31ad9")  # results/raw/bench/ann_probe__XL
PUBLISHED_INDEXED = 34220
PASSAGES = ("P0", "PH", "EP")


def cache_row(corpus: str, rule: str, texts: Sequence[str], model: str, write: bool,
              recheck: Callable[..., dict] = check_cache) -> dict:
    """The cache check of one variant: a seeded sample re-embedded against a cache
    file that was there before the run; otherwise not checked, and written if asked."""
    path = cache_file(texts, model, False)
    row = {"check": "cache_recompute", "corpus": corpus, "variant": rule,
           "passage_cache": path.name}
    if not path.exists():
        if write:
            embed_cached(texts, model, False, True)
        return {**row, "passed": None, "min_cosine": None, "chunks": 0, "cache_hit": False}
    vectors = embed_cached(texts, model, False, False)[0]
    found = recheck(texts, vectors, model, CHECK_COUNT, CHECK_SEED)
    return {**row, "passed": found["min_cosine"] >= CACHE_MIN_COS,
            "min_cosine": found["min_cosine"], "chunks": found["n"], "cache_hit": True}


def size_checks(size: str, write: bool) -> list[dict]:
    """Boundaries, lengths, the key separator, duplicates and the cache, per variant."""
    corpus = f"vault-{size}"
    docs = load_documents(corpus)
    chunks = chunk_documents(docs, *CHUNK)
    rows: list[dict] = []
    duplicates = sum(n - 1 for n in Counter(c.text for c in chunks).values() if n > 1)
    rows.append({"check": "duplicates", "corpus": corpus, "variant": "P0", "passed": True,
                 "chunks": len(chunks), "duplicate_texts": duplicates})
    for rule in PASSAGES:
        texts = passage_texts(docs, chunks, rule)  # raises on a moved boundary
        rows.append({"check": "boundaries", "corpus": corpus, "variant": rule, "passed": True,
                     "chunks": len(texts)})
        rows.append({"check": "no_separator", "corpus": corpus, "variant": rule,
                     "passed": not any("\x1f" in t for t in texts)})
        model = PASSAGE_MODEL[rule]
        longest = max(wordpiece_counter(model)(texts))
        rows.append({"check": "lengths", "corpus": corpus, "variant": rule,
                     "passed": longest <= MAX_WORDPIECE, "max_wordpiece": longest})
        cached = cache_row(corpus, rule, texts, model, write)
        rows.append(cached)
        checked = ("not checked (no cache file before this run)" if cached["passed"] is None
                   else f"min cosine {cached['min_cosine']:.6f}")
        print(f"{corpus} {rule}: {len(texts)} texts, longest {longest} wordpieces, "
              f"cache {'hit' if cached['cache_hit'] else 'new'}, {checked}", flush=True)
    return rows


def question_checks(sizes: Sequence[str]) -> list[dict]:
    """Q0 inside and outside the methods, the question texts, the published split."""
    questions = [q["question"] for q in load_questions(QUESTION_FILE)]
    noinst = check_noinst(questions)
    longest = check_lengths(questions, MAX_WORDPIECE, wordpiece_counter(EMBEDDER))
    e5_longest = max(wordpiece_counter(E5)(["query: " + q for q in questions]))
    rows = [{"check": "noinst_equal", "corpus": "vault", "variant": "Q0",
             "passed": noinst["min_cosine"] >= NOINST_MIN_COS, **noinst},
            {"check": "lengths", "corpus": "vault", "variant": "QI", "passed": True,
             "max_wordpiece": longest},
            {"check": "lengths", "corpus": "vault", "variant": "EQ",
             "passed": e5_longest <= MAX_WORDPIECE, "max_wordpiece": e5_longest},
            {"check": "no_separator", "corpus": "vault", "variant": "questions",
             "passed": not any("\x1f" in q for q in questions)}]
    if "XL" in sizes:
        chunks = chunk_documents(load_documents("vault-XL"), *CHUNK)
        hashes = split_hashes(len(chunks), PROBE_COUNT)
        indexed = len(chunks) - PROBE_COUNT
        rows.append({"check": "split_hashes", "corpus": "vault-XL", "variant": "P0",
                     "passed": hashes == PUBLISHED_HASHES and indexed == PUBLISHED_INDEXED,
                     "hashes": list(hashes), "indexed_rows": indexed})
    return rows


def service_check() -> dict:
    """Which services run now. Recorded, not enforced here: the probe enforces it when
    it starts, and other work on the machine may start services while this step runs."""
    services = stores.running_services()
    extra = sorted(set(services) - {"postgres", "qdrant"})
    return {"check": "services", "corpus": "", "variant": "", "passed": not extra,
            "services": services, "enforced": False}


def all_checks(sizes: Sequence[str], write: bool) -> list[dict]:
    rows = [row for size in sizes for row in size_checks(size, write)]
    return [*rows, *question_checks(sizes), service_check()]

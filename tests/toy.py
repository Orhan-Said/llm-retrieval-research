"""A four-note vault with hand-made vectors, so tests need no model download."""

import numpy as np

from lrr.arms.base import Bench
from lrr.corpus import Chunk
from lrr.llm import Call
from lrr.retrieval.index import Index, build_fts
from lrr.vault.parse import load_vault

NOTES = {
    "Alpha": ("---\ntype: project\nlead: '[[Delta]]'\nstatus: active\nbudget: 120\n"
              "tags:\n- project\n- q3\n---\n\n# Alpha\n\nAlpha depends on [[Gamma]]. Budget kiwi."),
    "Beta": ("---\ntype: project\nlead: '[[Delta]]'\nstatus: paused\nbudget: 80\n"
             "tags:\n- project\n---\n\n# Beta\n\nBeta is about bananas and kiwi kiwi."),
    "Gamma": ("---\ntype: incident\nseverity: SEV1\ndate: '2024-03-01'\n---\n\n# Gamma\n\n"
              "Root cause was a mango shortage."),
    "Delta": "---\ntype: person\nrole: Engineer\n---\n\n# Delta\n\nDelta wrote about [[Alpha]].",
}
# One axis per topic: kiwi, banana, mango, other.
VECTORS = {"Alpha": [0.6, 0, 0, 0.8], "Beta": [0.8, 0.6, 0, 0], "Gamma": [0, 0, 1, 0],
           "Delta": [0, 0, 0, 1]}
TOPICS = {"kiwi": [1, 0, 0, 0], "mango": [0, 0, 1, 0], "Alpha": [0.6, 0, 0, 0.8]}


def fake_embed(texts, *_args, **_kwargs):
    """The vector of the first topic word a text mentions; the 'other' axis if none."""
    rows = [next((v for word, v in TOPICS.items() if word in text), [0, 0, 0, 1])
            for text in texts]
    return np.array(rows, dtype=np.float32)


def make_bench(tmp_path) -> Bench:
    for title, text in NOTES.items():
        (tmp_path / f"{title}.md").write_text(text)
    chunks = [Chunk(f"{t}#0", t, 0, text, 20) for t, text in NOTES.items()]
    vectors = np.array([VECTORS[c.doc] for c in chunks], dtype=np.float32)
    index = Index("toy", dict(NOTES), chunks, vectors, "fake", build_fts(chunks),
                  load_vault(tmp_path), {c.doc: [i] for i, c in enumerate(chunks)})
    return Bench(index)


class FakeAsk:
    """Stands in for `lrr.llm.ask`: replays scripted replies and keeps what it was sent."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.seen: list[tuple[list, str]] = []

    async def __call__(self, messages, purpose, model="fake"):
        self.seen.append((messages, purpose))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply, Call(purpose, "fake", 100, 0, 0, 20, 0.5, 0.002)


# A twelve-note corpus where N01 and N02 have three chunks each, so that depth
# cut-offs and de-duplication of chunks from one note are exercised. Each chunk's
# dense score against the query is its first vector component; the order below is
# best first and interleaves the chunks of N01 and N02 with the other notes.
DEEP_ORDER = ["N01#0", "N01#1", "N02#0", "N03#0", "N01#2", "N04#0", "N02#1", "N05#0",
              "N06#0", "N07#0", "N08#0", "N02#2", "N09#0", "N10#0", "N11#0", "N12#0"]


def deep_embed(texts, *_args, **_kwargs):
    """Every query points along the first axis."""
    return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def make_deep_index() -> Index:
    chunks = []
    vectors = []
    for rank, chunk_id in enumerate(DEEP_ORDER):
        doc, position = chunk_id.split("#")
        score = 0.99 - 0.01 * rank
        chunks.append(Chunk(chunk_id, doc, int(position), f"{doc} part {position} kiwi", 5))
        vectors.append([score, float(np.sqrt(1 - score**2))])
    docs = {c.doc: "" for c in chunks}
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc, []).append(i)
    return Index("deep", docs, chunks, np.array(vectors, dtype=np.float32), "fake",
                 build_fts(chunks), None, by_doc)

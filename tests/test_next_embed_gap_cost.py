"""The embedding-cost step of embed_gap: interleaved order, two clocks, and a round
that raises kept and counted rather than dropped."""

import numpy as np

from lrr.next.embed_gap import cost

BASE = {"code": "k1", "commit": "c0ffee1"}


def test_variants_alternate_which_goes_first():
    assert [cost.order_of(r) for r in range(5)] == [
        ("P0", "PH"), ("PH", "P0"), ("P0", "PH"), ("PH", "P0"), ("P0", "PH")]


class Ticks:
    """A clock that advances one second per reading."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_a_failed_round_is_kept_and_counted():
    texts = {"P0": ["a b", "c"], "PH": ["T\n\na b", "T\n\nc"]}
    reference = {"P0": np.eye(2, dtype=np.float32), "PH": np.eye(2, dtype=np.float32)}
    calls = {"PH": 0}

    def encode(batch):
        if batch is texts["PH"]:
            calls["PH"] += 1
            if calls["PH"] == 4:  # the warm-up, rounds 0 and 1, then round 2
                raise RuntimeError("device lost")
        return np.eye(2, dtype=np.float32)

    rows = cost.cost_rows(texts, reference, 5, BASE, encode=encode,
                          tokenize=lambda batch: None,
                          wordpieces=lambda batch: sum(len(t.split()) for t in batch),
                          clock=Ticks(), load=lambda: 1.5)
    assert len(rows) == 10
    failed = [r for r in rows if r["error"]]
    assert [(r["passage_variant"], r["round"]) for r in failed] == [("PH", 2)]
    assert failed[0]["encode_s"] is None and failed[0]["error"] == "RuntimeError: device lost"
    ok = rows[0]
    assert (ok["passage_variant"], ok["order"], ok["texts"]) == ("P0", "P0 PH", 2)
    assert (ok["wordpiece_tokens"], ok["tokenize_s"], ok["encode_s"]) == (3, 1.0, 1.0)
    assert ok["min_cosine_vs_cache"] == 1.0 and ok["load1"] == 1.5
    assert rows[2]["passage_variant"] == "PH" and rows[2]["order"] == "PH P0"
    table = {r["passage_variant"]: r for r in cost.cost_table(rows)}
    assert (table["PH"]["failed_rounds"], table["P0"]["failed_rounds"]) == (1, 0)
    assert (table["P0"]["rounds"], table["P0"]["encode_s"]) == (5, 1.0)
    # Tokenising took as long as encoding in every round, so it is named the limiter.
    assert table["P0"]["limiter"] == "tokenisation on the CPU"
    assert table["P0"]["tokenize_share_max"] == 1.0
    assert table["P0"]["code"] == "k1"

import numpy as np
import pytest
from toy import fake_embed, make_bench

from lrr.arms import simple
from lrr.retrieval import methods


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(methods, "embed", fake_embed)
    monkeypatch.setattr(simple, "embed", fake_embed)
    # No model in tests: the stand-in reranker prefers passages that mention mango.
    monkeypatch.setattr(methods, "rerank", lambda _q, passages: np.array(
        [float("mango" in p) for p in passages], dtype=np.float32))
    return make_bench(tmp_path)

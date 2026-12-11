"""Toy data for the store_ops tests: ten rows of hand-made metadata, repeated, and
random unit vectors, so no test needs the vault, a model or a server."""

import numpy as np

from lrr.next.store_ops.meta import ChunkMeta

DIVISION = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
TYPE = ["incident", "person"] * 5
SEVERITY = ["SEV1", "", "SEV2", "", "SEV1", "", "SEV1", "", "SEV3", ""]
YEAR = [2023, 0, 2024, 0, 2023, 0, 2022, 0, 2023, 0]


def toy_meta(repeat: int = 1) -> ChunkMeta:
    return ChunkMeta(division=np.array(DIVISION * repeat), type=np.array(TYPE * repeat),
                     severity=np.array(SEVERITY * repeat), year=np.array(YEAR * repeat))


def unit(rows: int, dim: int, seed: int) -> np.ndarray:
    raw = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
    return raw / np.linalg.norm(raw, axis=1, keepdims=True)

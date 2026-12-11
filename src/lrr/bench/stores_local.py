"""In-process vector stores: a NumPy array, sqlite-vec and LanceDB.

Every store holds the same thing, a row number and a vector, and answers the same
question: the ten rows with the highest inner product. Each drop() deletes the
store's file or folder, so every build starts from nothing and `fresh` has nothing
to do.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import ClassVar, cast

import lancedb
import numpy as np
import pyarrow as pa
import sqlite_vec
from lancedb.query import LanceVectorQueryBuilder

from lrr.bench.data import BenchData, K
from lrr.bench.steps import StoreSteps


def tree_bytes(path: Path) -> dict[str, int]:
    """Disk blocks actually allocated, and the apparent size of the files."""
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    stats = [f.stat() for f in files]
    return {"allocated": sum(s.st_blocks * 512 for s in stats),
            "apparent": sum(s.st_size for s in stats)}


class NumpyStore(StoreSteps):
    """The reference: one .npy file read into memory and scanned in full."""

    name = "numpy"
    variants = ("exact",)

    def __init__(self, root: Path) -> None:
        self.path = root / "numpy" / "vectors.npy"
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def drop(self) -> None:
        self.path.unlink(missing_ok=True)

    def build(self, data: BenchData) -> dict[str, float]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.path, data.vectors)
        self.vectors = np.load(self.path)
        return {}

    def search(self, vector: np.ndarray, k: int, variant: str) -> list[int]:
        scores = self.vectors @ vector
        top = np.argpartition(-scores, k)[:k] if len(scores) > k else np.arange(len(scores))
        return top[np.argsort(-scores[top])].tolist()

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path)

    def info(self) -> dict:
        return {"index": "none, full scan", "size_scope": "the .npy file"}


class SqliteVecStore(StoreSteps):
    """sqlite-vec `vec0` table in one file. It scans every row (no ANN index)."""

    name = "sqlite-vec"
    variants = ("exact",)

    def __init__(self, root: Path) -> None:
        self.path = root / "sqlite-vec" / "vectors.db"
        self.db: sqlite3.Connection | None = None

    def drop(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None
        self.path.unlink(missing_ok=True)

    def build(self, data: BenchData) -> dict[str, float]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        dim = data.vectors.shape[1]
        db.execute(f"CREATE VIRTUAL TABLE vecs USING vec0(embedding float[{dim}] "
                   "distance_metric=cosine)")
        db.executemany("INSERT INTO vecs(rowid, embedding) VALUES (?, ?)",
                       ((i + 1, v.tobytes()) for i, v in enumerate(data.vectors)))
        db.commit()
        self.db = db
        return {}

    def search(self, vector: np.ndarray, k: int, variant: str) -> list[int]:
        assert self.db is not None
        rows = self.db.execute(
            "SELECT rowid FROM vecs WHERE embedding MATCH ? AND k = ? ORDER BY distance",
            (vector.tobytes(), k)).fetchall()
        return [int(r[0]) - 1 for r in rows]

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path)

    def info(self) -> dict:
        # the default rollback journal is deleted at commit, so the file is all there is
        return {"index": "none, full scan", "size_scope": "the SQLite database file"}


class LanceStore(StoreSteps):
    """LanceDB table on local disk, either unindexed (what its docs advise below
    about 100K rows) or with an IVF_HNSW_SQ index. `partitions` sets the number of
    IVF partitions; left out, the library chooses, and in lancedb 0.42.1 that is one
    partition for tables far below a million rows. info() reports the count the
    index really has and the probe bounds each search setting runs with, read from
    the query plan, because none of them is visible in the index listing."""

    # variant -> (ef, refine_factor). ef 15 is the library default for ten results.
    # Refining re-scores candidates with the full vectors, undoing quantisation error.
    SEARCH: ClassVar[dict[str, tuple[int, int]]] = {
        "ef15": (15, 0), "ef100": (100, 0), "ef400-refine10": (400, 10)}
    PLAN: ClassVar[dict[str, str]] = {
        "ranked": r"partitions_ranked=(\d+)", "partitions_searched": r"partitions_searched=(\d+)",
        "minimum_nprobes": r"minimum_nprobes=(\w+)", "maximum_nprobes": r"maximum_nprobes=([\w()]+)"}

    def __init__(self, root: Path, indexed: bool, partitions: int | None = None) -> None:
        self.indexed = indexed
        self.partitions = partitions
        self.name = ("lancedb" if not indexed else
                     f"lancedb-hnsw-{partitions}part" if partitions else "lancedb-hnsw")
        self.variants = tuple(self.SEARCH) if indexed else ("exact",)
        self.path = root / self.name
        self.table = None
        self.index_error = ""
        self.probe = np.zeros(0, dtype=np.float32)

    def drop(self) -> None:
        self.table = None
        shutil.rmtree(self.path, ignore_errors=True)

    def build(self, data: BenchData) -> dict[str, float]:
        n, dim = data.vectors.shape
        rows = pa.table({
            "id": pa.array(range(n), pa.int32()),
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(data.vectors.ravel(), pa.float32()), dim),
        })
        start = time.perf_counter()
        table = lancedb.connect(self.path).create_table("vecs", data=rows, mode="overwrite")
        loaded = time.perf_counter()
        self.index_error = ""
        self.probe = data.vectors[0]
        if self.indexed:
            try:  # num_partitions None leaves the count to the library
                table.create_index(metric="dot", index_type="IVF_HNSW_SQ",
                                   num_partitions=self.partitions)
            except (RuntimeError, ValueError, OSError) as error:  # too few rows to train on
                self.index_error = f"{type(error).__name__}: {error}"[:200]
        self.table = table
        return {"load_s": loaded - start, "index_s": time.perf_counter() - loaded}

    def _query(self, vector: np.ndarray, k: int, variant: str) -> LanceVectorQueryBuilder:
        assert self.table is not None
        search = cast(LanceVectorQueryBuilder, self.table.search(vector))
        query = search.distance_type("dot").limit(k).select(["id"])
        if variant in self.SEARCH:
            ef, refine = self.SEARCH[variant]
            query = query.ef(ef)
            if refine:
                query = query.refine_factor(refine)
        return query

    def search(self, vector: np.ndarray, k: int, variant: str) -> list[int]:
        return self._query(vector, k, variant).to_arrow()["id"].to_pylist()

    def _routing(self) -> dict:
        """Partition count and probe bounds, read from the analysed plan of one query
        (the first row's vector) per search setting. The IVF step ranks every
        partition's centroid, so `partitions_ranked` is the partition count."""
        probes: dict[str, dict] = {}
        ranked = None
        for variant, (ef, refine) in self.SEARCH.items():
            plan = self._query(self.probe, K, variant).analyze_plan()
            found = {key: m.group(1) for key, pattern in self.PLAN.items()
                     if (m := re.search(pattern, plan))}
            ranked = int(found.pop("ranked")) if "ranked" in found else ranked
            searched = found.pop("partitions_searched", None)
            probes[variant] = {"ef": ef, "refine_factor": refine, **found,
                               "partitions_searched": None if searched is None else int(searched)}
        return {"ivf_partitions": ranked, "probes": probes}

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path)

    def info(self) -> dict:
        assert self.table is not None
        indices = [str(i) for i in self.table.list_indices()]
        routing = self._routing() if indices else {}
        return {"index": indices or "none, full scan", "index_error": self.index_error,
                "size_scope": "the table folder: data files, version manifests and any index",
                **routing}

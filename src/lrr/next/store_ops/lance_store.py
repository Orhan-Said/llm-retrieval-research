"""LanceDB with metadata: an unindexed table (exact scan) or the published IVF_HNSW_SQ
index, optionally with scalar indexes on the filter columns; writes, optimize(), read
consistency and query plans.

`LanceVectorQueryBuilder.where` (lancedb 0.42.1) defaults to `prefilter=None` and then
leaves the flag unset, so every filtered query passes `prefilter=True` itself. The
vector index is created as the published `LanceStore` creates it.
"""

from __future__ import annotations

import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import ClassVar, cast

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.query import LanceVectorQueryBuilder

from lrr.next.store_ops.dialects import check_name, lance_where
from lrr.next.store_ops.local_stores import tree_bytes
from lrr.next.store_ops.meta import ChunkMeta
from lrr.next.store_ops.settings import Filter, K

VECTOR_INDEX = "vector_idx"  # the name lancedb gives the index on column "vector"
# Documented for filtered scans: bitmaps for the few-valued text columns, B-trees for
# the integers.
SCALAR = (("type", "BITMAP"), ("severity", "BITMAP"), ("division", "BTREE"), ("year", "BTREE"))
FLAT_NODE = "KNNVectorDistance"  # the plan node that scores rows outside the index


def arrow_rows(ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> pa.Table:
    dim = vectors.shape[1]
    return pa.table({
        "id": pa.array(np.asarray(ids, dtype=np.int64), pa.int64()),
        "vector": pa.FixedSizeListArray.from_arrays(
            pa.array(np.ascontiguousarray(vectors, dtype=np.float32).ravel(), pa.float32()), dim),
        "division": pa.array(meta.division.astype(np.int32), pa.int32()),
        "type": pa.array(meta.type.tolist(), pa.string()),
        "severity": pa.array(meta.severity.tolist(), pa.string()),
        "year": pa.array(meta.year.astype(np.int32), pa.int32()),
    })


def _id_list(ids: list[int] | np.ndarray) -> str:
    return ", ".join(str(int(i)) for i in ids)


class MetaLance:
    """One LanceDB table in its own folder. `consistency_s` is the connection's
    `read_consistency_interval` in seconds; None is the library default, under which
    a handle does not see writes made through another handle."""

    # variant -> (ef, refine factor, approx mode); unindexed variants scan exactly.
    SEARCH: ClassVar[dict[str, tuple[int, int, str | None]]] = {
        "ef15": (15, 0, None), "ef15-scalar": (15, 0, None), "ef100": (100, 0, None),
        "ef15-fast": (15, 0, "fast"), "ef400-refine10": (400, 10, None)}

    def __init__(self, root: Path, obj: str, indexed: bool, scalar: bool,
                 consistency_s: float | None = None,
                 variants: tuple[str, ...] | None = None) -> None:
        self.obj = check_name(obj)
        self.indexed, self.scalar, self.consistency_s = indexed, scalar, consistency_s
        self.name = "lancedb-hnsw" if indexed else "lancedb"
        default = (("ef15-scalar",) if scalar else ("ef15", "ef100", "ef15-fast")) if indexed \
            else (("scalar",) if scalar else ("prefilter",))
        self.variants = variants or default
        unknown = [v for v in self.variants if indexed and v not in self.SEARCH]
        if unknown:
            raise ValueError(f"{obj}: unknown search settings {unknown}")
        self.root = root
        self.path = root / obj
        self.table = None
        self.index_error = ""

    def fresh(self) -> None:
        """drop() deletes the folder, so a build starts from nothing."""

    def drop(self) -> None:
        self.table = None
        shutil.rmtree(self.path, ignore_errors=True)

    def _connect(self):
        interval = None if self.consistency_s is None else timedelta(seconds=self.consistency_s)
        return lancedb.connect(self.path, read_consistency_interval=interval)

    def build(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> dict[str, float]:
        start = time.perf_counter()
        table = self._connect().create_table("vecs", data=arrow_rows(ids, vectors, meta),
                                             mode="overwrite")
        loaded = time.perf_counter()
        if self.indexed:
            table.create_index(metric="dot", index_type="IVF_HNSW_SQ")
        indexed = time.perf_counter()
        if self.scalar:
            for column, kind in SCALAR:
                table.create_scalar_index(column, index_type=kind)  # type: ignore[arg-type]
        self.table = table
        return {"load_s": loaded - start, "index_s": indexed - loaded,
                "scalar_index_s": time.perf_counter() - indexed}

    def attach(self) -> None:
        self.table = self._connect().open_table("vecs")

    def _table(self):
        if self.table is None:
            raise RuntimeError(f"{self.obj}: not built or attached")
        return self.table

    def use_variant(self, variant: str, f: Filter | None, probe: np.ndarray, k: int) -> None:
        """Nothing to switch: the settings travel with every query."""

    def query(self, vector: np.ndarray, k: int, variant: str,
              f: Filter | None) -> LanceVectorQueryBuilder:
        search = cast(LanceVectorQueryBuilder, self._table().search(vector))
        built = search.distance_type("dot").limit(k).select(["id"])
        if f is not None:
            built = built.where(lance_where(f), prefilter=True)
        if self.indexed and variant in self.SEARCH:
            ef, refine, mode = self.SEARCH[variant]
            built = built.ef(ef)
            if refine:
                built = built.refine_factor(refine)
            if mode:
                built = built.approx_mode(mode)  # type: ignore[arg-type]
        return built

    def search(self, vector: np.ndarray, k: int, variant: str, f: Filter | None) -> list[int]:
        return [int(i) for i in self.query(vector, k, variant, f).to_arrow()["id"].to_pylist()]

    def exact_search(self, vector: np.ndarray, k: int) -> list[int]:
        search = cast(LanceVectorQueryBuilder, self._table().search(vector))
        found = search.bypass_vector_index().distance_type("dot").limit(k).select(["id"])
        return [int(i) for i in found.to_arrow()["id"].to_pylist()]

    def _rows(self, ids: list[int] | np.ndarray, columns: list[str]) -> pa.Table:
        return (self._table().search().where(f"id IN ({_id_list(ids)})").select(columns)
                .limit(len(ids)).to_arrow())

    def lookup(self, ids: list[int]) -> dict[int, np.ndarray]:
        if not ids:
            return {}
        rows = self._rows(ids, ["id", "vector"])
        return {int(i): np.asarray(v, dtype=np.float32) for i, v in
                zip(rows["id"].to_pylist(), rows["vector"].to_pylist(), strict=True)}

    def plan(self, variant: str, f: Filter | None, probe: np.ndarray) -> dict:
        """The analysed plan of one query: its node lines, and the first node that
        scores rows outside the vector index, if any."""
        text = self.query(probe, K, variant, f).analyze_plan()
        nodes = [line.strip().split(":")[0].split(",")[0] for line in text.splitlines()
                 if line.strip()]
        flat = next((n for n in nodes if n.startswith(FLAT_NODE)), "") if self.indexed else ""
        return {"nodes": nodes, "flat_node": flat}

    def insert(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> None:
        self._table().add(arrow_rows(ids, vectors, meta))

    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        """merge_insert with whole rows: the stored metadata, the new vectors."""
        old = self._rows(ids, ["id", "division", "type", "severity", "year"])
        position = {int(i): n for n, i in enumerate(old["id"].to_pylist())}
        order = [position[int(i)] for i in ids]
        meta = ChunkMeta(division=np.array(old["division"].to_pylist())[order],
                         type=np.array(old["type"].to_pylist())[order],
                         severity=np.array(old["severity"].to_pylist())[order],
                         year=np.array(old["year"].to_pylist())[order])
        (self._table().merge_insert("id").when_matched_update_all()
         .when_not_matched_insert_all().execute(arrow_rows(ids, vectors, meta)))

    def delete(self, ids: np.ndarray) -> None:
        self._table().delete(f"id IN ({_id_list(ids)})")

    def maintain(self) -> dict[str, float]:
        """Compaction, pruning of every old version, and new rows added to the
        indexes. The caller closes every other reader of the table first."""
        start = time.perf_counter()
        self._table().optimize(cleanup_older_than=timedelta(0))
        return {"maintain_s": time.perf_counter() - start}

    def count(self) -> int:
        return int(self._table().count_rows())

    def info(self) -> dict:
        table = self._table()
        names = [i.name for i in table.list_indices()]
        stats = table.index_stats(VECTOR_INDEX) if VECTOR_INDEX in names else None
        return {"index": names or "none, full scan",
                "unindexed_rows": stats.num_unindexed_rows if stats else None,
                "indexed_rows": stats.num_indexed_rows if stats else None,
                "versions": len(table.list_versions()),
                "size_scope": "the table folder: data files, version manifests and indexes"}

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path)

    def durability(self) -> dict:
        return {"storage": "local files, lancedb defaults", "storage_options": None,
                "read_consistency_s": self.consistency_s}

    def spec(self) -> dict:
        return {"kind": "lance", "root": str(self.root), "obj": self.obj,
                "indexed": self.indexed, "scalar": self.scalar,
                "consistency_s": self.consistency_s, "variants": list(self.variants)}

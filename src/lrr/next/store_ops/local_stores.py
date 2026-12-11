"""NumPy and sqlite-vec with metadata, writes and lookup by id.

These are new classes, not the published `NumpyStore` and `SqliteVecStore`, because
those hold only a row number and a vector. Both are exact: NumPy scans the rows that
pass the filter; sqlite-vec's `vec0` table has no approximate index and applies the
filter in the same statement as the k nearest rows. Row ids are the chunk ids; the
sqlite rowid is the id plus one, as in the published class.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import numpy as np
import sqlite_vec

from lrr.next.store_ops.dialects import check_name, sqlite_where
from lrr.next.store_ops.meta import ChunkMeta, mask
from lrr.next.store_ops.settings import Filter


def tree_bytes(path: Path) -> dict[str, int]:
    """Disk blocks allocated and apparent size of a file or folder (as
    `lrr.bench.stores_local.tree_bytes`, repeated so workers need not import torch)."""
    if not path.exists():
        return {"allocated": 0, "apparent": 0}
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    stats = [f.stat() for f in files]
    return {"allocated": sum(s.st_blocks * 512 for s in stats),
            "apparent": sum(s.st_size for s in stats)}


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k highest scores, best first (the published scan)."""
    top = np.argpartition(-scores, k)[:k] if len(scores) > k else np.arange(len(scores))
    return top[np.argsort(-scores[top])]


class MaskedNumpy:
    """The reference: the rows in memory, a Boolean mask for the filter, then the
    published full scan over the rows that pass. Writes build new arrays; its write
    rate is not comparable with the stores that write to disk."""

    name = "numpy"

    def __init__(self, root: Path, obj: str, variants: tuple[str, ...] = ("masked",)) -> None:
        self.obj = check_name(obj)
        self.variants = variants
        self.root = root
        self.folder = root / obj
        self.ids = np.zeros(0, dtype=np.int64)
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.meta: ChunkMeta | None = None

    def fresh(self) -> None:
        """drop() deletes everything, so a build starts from nothing."""

    def drop(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)
        self.ids, self.vectors, self.meta = (np.zeros(0, dtype=np.int64),
                                             np.zeros((0, 0), dtype=np.float32), None)

    def build(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> dict[str, float]:
        self.folder.mkdir(parents=True, exist_ok=True)
        np.save(self.folder / "vectors.npy", np.ascontiguousarray(vectors, dtype=np.float32))
        np.save(self.folder / "ids.npy", np.asarray(ids, dtype=np.int64))
        np.savez(self.folder / "meta.npz", division=meta.division, type=meta.type,
                 severity=meta.severity, year=meta.year)
        self.attach()
        return {}

    def attach(self) -> None:
        """Open the saved rows; the vectors are memory-mapped, so processes that open
        the same file share its pages."""
        self.vectors = np.load(self.folder / "vectors.npy", mmap_mode="r")
        self.ids = np.load(self.folder / "ids.npy")
        saved = np.load(self.folder / "meta.npz")
        self.meta = ChunkMeta(saved["division"], saved["type"], saved["severity"],
                              saved["year"])

    def use_variant(self, variant: str, f: Filter | None, probe: np.ndarray, k: int) -> None:
        """Nothing to switch."""

    def _meta(self) -> ChunkMeta:
        if self.meta is None:
            raise RuntimeError(f"{self.obj}: not built or attached")
        return self.meta

    def search(self, vector: np.ndarray, k: int, variant: str, f: Filter | None) -> list[int]:
        if f is None:
            return self.ids[top_k(self.vectors @ vector, k)].tolist()
        rows = np.flatnonzero(mask(f, self._meta()))
        return self.ids[rows[top_k(self.vectors[rows] @ vector, k)]].tolist()

    def exact_search(self, vector: np.ndarray, k: int) -> list[int]:
        return self.search(vector, k, self.variants[0], None)

    def lookup(self, ids: list[int]) -> dict[int, np.ndarray]:
        position = {int(i): p for p, i in enumerate(self.ids)}
        return {i: np.array(self.vectors[position[i]]) for i in ids if i in position}

    def plan(self, variant: str, f: Filter | None, probe: np.ndarray) -> dict:
        return {}

    def insert(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> None:
        old = self._meta()
        self.ids = np.concatenate([self.ids, ids])
        self.vectors = np.concatenate([self.vectors, vectors])
        self.meta = ChunkMeta(*(np.concatenate([a, b]) for a, b in zip(
            (old.division, old.type, old.severity, old.year),
            (meta.division, meta.type, meta.severity, meta.year), strict=True)))

    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        position = {int(i): p for p, i in enumerate(self.ids)}
        changed = np.array(self.vectors)  # a new array; the old one is left as it was
        changed[[position[int(i)] for i in ids]] = vectors
        self.vectors = changed

    def delete(self, ids: np.ndarray) -> None:
        keep = ~np.isin(self.ids, ids)
        self.ids, self.vectors = self.ids[keep], self.vectors[keep]
        self.meta = self._meta().take(np.flatnonzero(keep))

    def maintain(self) -> dict[str, float]:
        return {}

    def count(self) -> int:
        return len(self.ids)

    def info(self) -> dict:
        return {"index": "none, masked full scan", "size_scope": "the saved .npy files"}

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.folder)

    def durability(self) -> dict:
        return {"writes": "new arrays in memory, not written to disk"}

    def spec(self) -> dict:
        return {"kind": "numpy", "root": str(self.root), "obj": self.obj,
                "variants": list(self.variants)}


class MetaSqliteVec:
    """sqlite-vec `vec0` with metadata columns, optionally `division` as its
    partition key, in one file; the default rollback journal unless `wal`."""

    name = "sqlite-vec"

    def __init__(self, root: Path, obj: str, partition: bool, wal: bool = False,
                 variants: tuple[str, ...] | None = None) -> None:
        self.obj = check_name(obj)
        self.partition, self.wal = partition, wal
        self.variants = variants or (("partition",) if partition else ("meta",))
        self.root = root
        self.path = root / obj / "vectors.db"
        self.db: sqlite3.Connection | None = None

    def fresh(self) -> None:
        """drop() deletes the file, so a build starts from nothing."""

    def drop(self) -> None:
        self.close()
        shutil.rmtree(self.path.parent, ignore_errors=True)

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
            self.db = None

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        if self.wal:
            db.execute("PRAGMA journal_mode=WAL")
        return db

    def build(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> dict[str, float]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        key = " partition key" if self.partition else ""
        db.execute(f"CREATE VIRTUAL TABLE vecs USING vec0(division integer{key}, "
                   f"embedding float[{vectors.shape[1]}] distance_metric=cosine, "
                   "type text, severity text, year integer)")
        self.db = db
        self.insert(ids, vectors, meta)
        return {}

    def attach(self) -> None:
        self.db = self._connect()

    def _db(self) -> sqlite3.Connection:
        if self.db is None:
            raise RuntimeError(f"{self.obj}: not built or attached")
        return self.db

    def use_variant(self, variant: str, f: Filter | None, probe: np.ndarray, k: int) -> None:
        """Nothing to switch: the statement is planned by sqlite-vec itself."""

    def search(self, vector: np.ndarray, k: int, variant: str, f: Filter | None) -> list[int]:
        where, params = sqlite_where(f) if f is not None else ("", [])
        text = ("SELECT rowid FROM vecs WHERE embedding MATCH ? AND k = ?"
                + (f" AND {where}" if where else "") + " ORDER BY distance")
        blob = np.ascontiguousarray(vector, dtype=np.float32).tobytes()
        return [int(r[0]) - 1 for r in self._db().execute(text, (blob, k, *params))]

    def exact_search(self, vector: np.ndarray, k: int) -> list[int]:
        return self.search(vector, k, self.variants[0], None)

    def lookup(self, ids: list[int]) -> dict[int, np.ndarray]:
        if not ids:
            return {}
        marks = ", ".join("?" * len(ids))
        rows = self._db().execute(f"SELECT rowid, embedding FROM vecs WHERE rowid IN ({marks})",
                                  [i + 1 for i in ids]).fetchall()
        return {int(r[0]) - 1: np.frombuffer(r[1], dtype=np.float32).copy() for r in rows}

    def plan(self, variant: str, f: Filter | None, probe: np.ndarray) -> dict:
        return {}

    def insert(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> None:
        rows = ((int(i) + 1, int(meta.division[n]),
                 np.ascontiguousarray(vectors[n], dtype=np.float32).tobytes(),
                 str(meta.type[n]), str(meta.severity[n]), int(meta.year[n]))
                for n, i in enumerate(ids))
        with self._db() as db:  # one transaction per call
            db.executemany("INSERT INTO vecs(rowid, division, embedding, type, severity, year) "
                           "VALUES (?, ?, ?, ?, ?, ?)", rows)

    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        with self._db() as db:
            db.executemany("UPDATE vecs SET embedding = ? WHERE rowid = ?",
                           ((np.ascontiguousarray(v, dtype=np.float32).tobytes(), int(i) + 1)
                            for i, v in zip(ids, vectors, strict=True)))

    def delete(self, ids: np.ndarray) -> None:
        with self._db() as db:
            db.executemany("DELETE FROM vecs WHERE rowid = ?", ((int(i) + 1,) for i in ids))

    def maintain(self) -> dict[str, float]:
        return {}

    def count(self) -> int:
        return int(self._db().execute("SELECT count(*) FROM vecs").fetchone()[0])

    def info(self) -> dict:
        return {"index": "none, full scan", "partition_key": "division" if self.partition else None,
                "size_scope": "the SQLite database file and any WAL"}

    def size_bytes(self) -> dict[str, int]:
        return tree_bytes(self.path.parent)

    def durability(self) -> dict:
        db = self._db()
        return {"journal_mode": str(db.execute("PRAGMA journal_mode").fetchone()[0]),
                "synchronous": int(db.execute("PRAGMA synchronous").fetchone()[0]),
                "sqlite": sqlite3.sqlite_version}

    def spec(self) -> dict:
        return {"kind": "sqlite", "root": str(self.root), "obj": self.obj,
                "partition": self.partition, "wal": self.wal, "variants": list(self.variants)}

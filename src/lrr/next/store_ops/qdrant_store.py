"""Qdrant with payload, optional payload indexes, writes, and the search path each
segment took, read from the server's level-4 telemetry.

Payload indexes are created right after the collection and before the upload, as
Qdrant's documentation advises, so every segment is built with them. Telemetry is
parsed from the raw JSON, because counters that are zero are left out of it and the
client's pydantic model requires them.
"""

from __future__ import annotations

import json
import time
import urllib.request

import numpy as np
from qdrant_client import QdrantClient, models

from lrr.next.store_ops.dialects import check_name, qdrant_filter
from lrr.next.store_ops.meta import ChunkMeta
from lrr.next.store_ops.settings import QDRANT, QDRANT_CONTAINER, QDRANT_HTTP, Filter

GREEN_HOLD_S = 2.0  # green must hold this long: the optimiser starts after a delay
GREEN_TIMEOUT_S = 900.0
PATHS = ("filtered_plain", "filtered_small_cardinality", "filtered_large_cardinality",
         "filtered_acorn", "filtered_exact")
INTEGER = models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER, lookup=True,
                                    range=True)
PAYLOAD_INDEXES = (("type", models.PayloadSchemaType.KEYWORD),
                   ("severity", models.PayloadSchemaType.KEYWORD),
                   ("division", INTEGER), ("year", INTEGER))
PARAMS: dict[str, models.SearchParams | None] = {
    "default": None, "indexed": None, "fst1000": None,
    "exact": models.SearchParams(exact=True),
    "indexed-ef256": models.SearchParams(hnsw_ef=256),
    "indexed-acorn": models.SearchParams(acorn=models.AcornSearchParams(enable=True)),
    "ef1024": models.SearchParams(hnsw_ef=1024),  # widest published setting
}


class MetaQdrant:
    name = "qdrant"

    def __init__(self, collection: str, payload_index: bool,
                 full_scan_threshold: int | None = None,
                 variants: tuple[str, ...] | None = None) -> None:
        self.obj = check_name(collection)
        self.payload_index, self.full_scan_threshold = payload_index, full_scan_threshold
        default = (("fst1000",) if full_scan_threshold else
                   ("indexed", "indexed-ef256", "indexed-acorn") if payload_index
                   else ("default",))
        self.variants = variants or default
        unknown = [v for v in self.variants if v not in PARAMS]
        if unknown:
            raise ValueError(f"{collection}: unknown variants {unknown}")
        self.client = QdrantClient(**QDRANT, prefer_grpc=True, timeout=120)

    def fresh(self) -> None:
        """drop() deletes the collection and its folder."""

    def drop(self) -> None:
        self.client.delete_collection(self.obj)

    def build(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> dict[str, float]:
        start = time.perf_counter()
        hnsw = (models.HnswConfigDiff(full_scan_threshold=self.full_scan_threshold)
                if self.full_scan_threshold else None)
        self.client.create_collection(
            self.obj, vectors_config=models.VectorParams(size=int(vectors.shape[1]),
                                                         distance=models.Distance.DOT),
            hnsw_config=hnsw)
        if self.payload_index:
            for field, schema in PAYLOAD_INDEXES:
                self.client.create_payload_index(self.obj, field_name=field,
                                                 field_schema=schema, wait=True)
        self.client.upload_collection(self.obj, vectors=vectors, ids=[int(i) for i in ids],
                                      payload=[meta.row(n) for n in range(len(ids))],
                                      batch_size=256, wait=True)
        loaded = time.perf_counter()
        ready = self.wait_green()
        return {"load_s": loaded - start, "index_s": ready - loaded}

    def wait_green(self) -> float:
        """The moment the collection turned green and then stayed green for
        GREEN_HOLD_S (the published `_wait_until_optimised` rule)."""
        deadline = time.monotonic() + GREEN_TIMEOUT_S
        green_since: float | None = None
        while True:
            got = self.client.get_collection(self.obj)
            now = time.perf_counter()
            green_since = (green_since or now) if str(got.status).endswith("green") else None
            if green_since is not None and now - green_since >= GREEN_HOLD_S:
                return green_since
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.obj}: {got.status} after {GREEN_TIMEOUT_S} s")
            time.sleep(0.05)

    def settle(self) -> dict[str, float]:
        """Wait until the collection folder stops changing (the published `settle`).
        Imported here because lrr.bench.stores_server imports torch through
        lrr.bench.data, and worker processes import this module."""
        from lrr.bench.stores_server import QdrantStore

        published = QdrantStore.__new__(QdrantStore)
        published.collection = self.obj
        return published.settle()

    def attach(self) -> None:
        """The collection is on the server; the client is all a reader needs."""

    def use_variant(self, variant: str, f: Filter | None, probe: np.ndarray, k: int) -> None:
        """Nothing to switch: the parameters travel with every query."""

    def search(self, vector: np.ndarray, k: int, variant: str, f: Filter | None) -> list[int]:
        found = self.client.query_points(
            self.obj, query=vector, limit=k, with_payload=False, search_params=PARAMS[variant],
            query_filter=qdrant_filter(f) if f is not None else None)
        return [int(p.id) for p in found.points]

    def exact_search(self, vector: np.ndarray, k: int) -> list[int]:
        return self.search(vector, k, "exact", None)

    def lookup(self, ids: list[int]) -> dict[int, np.ndarray]:
        points = self.client.retrieve(self.obj, ids=[int(i) for i in ids], with_vectors=True,
                                      with_payload=False)
        return {int(p.id): np.asarray(p.vector, dtype=np.float32) for p in points}

    def plan(self, variant: str, f: Filter | None, probe: np.ndarray) -> dict:
        return {}

    def insert(self, ids: np.ndarray, vectors: np.ndarray, meta: ChunkMeta) -> None:
        points = [models.PointStruct(id=int(i), vector=vectors[n].tolist(), payload=meta.row(n))
                  for n, i in enumerate(ids)]
        self.client.upsert(self.obj, points=points, wait=True)

    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None:
        points = [models.PointVectors(id=int(i), vector=v.tolist())
                  for i, v in zip(ids, vectors, strict=True)]
        self.client.update_vectors(self.obj, points=points, wait=True)

    def delete(self, ids: np.ndarray) -> None:
        self.client.delete(self.obj, points_selector=models.PointIdsList(
            points=[int(i) for i in ids]), wait=True)

    def maintain(self) -> dict[str, float]:
        start = time.perf_counter()
        self.wait_green()
        settled = self.settle()
        return {"maintain_s": time.perf_counter() - start, **settled}

    def count(self) -> int:
        return int(self.client.count(self.obj, exact=True).count)

    def info(self) -> dict:
        got = self.client.get_collection(self.obj)
        return {"status": str(got.status), "points": got.points_count,
                "indexed_vectors": got.indexed_vectors_count, "segments": got.segments_count,
                "payload_index": self.payload_index,
                "full_scan_threshold": got.config.hnsw_config.full_scan_threshold}

    def config(self) -> dict:
        return self.client.get_collection(self.obj).config.model_dump(mode="json")

    def size_bytes(self) -> dict[str, int]:
        # imported here for the reason settle() gives
        from lrr.bench.stores_server import container_bytes

        return container_bytes(QDRANT_CONTAINER, f"/qdrant/storage/collections/{self.obj}")

    def durability(self) -> dict:
        wal = self.client.get_collection(self.obj).config.wal_config
        return {"wait": True, "wal": wal.model_dump(mode="json") if wal else None}

    def floor(self) -> None:
        self.client.collection_exists(self.obj)

    def spec(self) -> dict:
        return {"kind": "qdrant", "collection": self.obj, "payload_index": self.payload_index,
                "full_scan_threshold": self.full_scan_threshold, "variants": list(self.variants)}


def parse_telemetry(document: dict, collection: str) -> dict[str, dict]:
    """Segment uuid -> its point count and the count of every search path, with the
    counters the server left out read as 0. A collection not in the document raises."""
    listed = document["result"]["collections"]["collections"]
    found = next((c for c in listed if c.get("id") == collection), None)
    if found is None:
        raise KeyError(f"telemetry lists no collection {collection!r}")
    segments: dict[str, dict] = {}
    for shard in found.get("shards", []):
        for segment in (shard.get("local") or {}).get("segments", []):
            searches = segment.get("vector_index_searches", [])
            counts = {p: sum(int((s.get(p) or {}).get("count", 0)) for s in searches)
                      for p in PATHS}
            segments[segment["info"]["uuid"]] = {
                "num_points": int(segment["info"].get("num_points", 0)), **counts}
    return segments


def read_telemetry(collection: str) -> dict[str, dict]:
    with urllib.request.urlopen(f"{QDRANT_HTTP}/telemetry?details_level=4", timeout=60) as got:
        return parse_telemetry(json.load(got), collection)


def path_delta(before: dict[str, dict], after: dict[str, dict], queries: int) -> dict:
    """How often each path ran in the pass. `cover` is the number of filtered
    searches over queries times segments: 1 when every query searched every segment
    once. A segment replaced during the pass makes the counts unusable."""
    if set(before) != set(after):
        return {**dict.fromkeys(PATHS), "segments": len(after), "cover": None,
                "status": "unknown"}
    diffs = {p: sum(after[s][p] - before[s][p] for s in after) for p in PATHS}
    total = queries * len(after)
    return {**diffs, "segments": len(after),
            "cover": sum(diffs.values()) / total if total else None, "status": "ok"}

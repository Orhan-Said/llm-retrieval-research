"""The fixed settings of the store_ops follow-up, each with its reason, the filter
model, and the interface every store of the three benchmarks offers.

This module imports neither `lrr.bench.data` nor `lrr.embed` nor `lrr.corpus`, because
the client and reader processes of the concurrency and writes benchmarks import it
and must start without torch (about 4 s and 400 MB per process). That is why the
connection settings and K are repeated here; a test checks they equal the published
ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

SLUG = "store_ops"
ROOT = Path(__file__).resolve().parents[4]
# Local stores live under the git-ignored index folder, apart from data/index/bench of
# the published benchmark. A trial run points --root at a scratch folder instead.
STORE_ROOT = ROOT / "data" / "index" / "next" / "store_ops"
PUBLISHED_BENCH = ROOT / "results" / "raw" / "bench"

SIZE = "XL"  # where the published benchmark separates the stores; 1 % filters keep 276+
XL_ROWS = 34400  # chunks of the XL vault, the size the write shares below were set at
K = 10  # same k as the published benchmark (lrr.bench.data.K)
SEED = 20261209  # the repository's seed: write plan and samples
LOAD_SEED = 20261210  # load-order permutation, a stream apart from the write plan
FILTER_BUILDS = 3  # HNSW builds differ; 3 as probe_ann.BUILDS keeps the run near an hour
ROUNDS = 5  # the repository's minimum, plus one warm-up round that is thrown away
LATENCY_PER_TYPE = 12  # 48 timed questions per round
WRITE_BATCH = 32  # a sync of a few edited notes
WRITE_BATCH_SWEEP = (1, 1024)  # one row per call, and bulk import
WRITE_REPEATS = 5  # the timing rule's minimum; also 5 rebuilds for the spread of H2(d)
HELD_OUT_SHARE = 0.1  # the last tenth of divisions arrives as inserts: 360 to 399 at XL
UPDATE_SHARE = 1000 / XL_ROWS  # 1,000 rows at XL, enough to move many exact top tens
DELETE_SHARE = 0.1  # 3,440 at XL, below Qdrant's deleted_threshold of 0.2
VISIBLE_SAMPLE = 100  # per phase; Wilson width about 0.04 at 100 of 100
WRITE_FILTER = "type10"  # holds about a tenth of the inserted rows; scope10 holds none

CLIENTS_PROCESS = (1, 2, 4, 8, 16)  # up to the 16 cores of the machine
CLIENTS_THREAD = (1, 4, 16)  # enough points for the thread against process comparison
WARMUP_S = 1.0  # connection and cache warm-up per cell
MEASURE_MIN_S = 5.0  # with MIN_QUERIES, a p95 for every cell within a ~20 minute round
MIN_QUERIES = 400
MAX_MEASURE_S = 30.0
P95_MIN_N = 200  # below these counts the percentile is left empty
P99_MIN_N = 1000
CONC_ROUNDS = 5  # the timing rule
GATE_WATCH_S = 30.0  # the last 30 s must have been quiet
GATE_POLL_S = 5.0
GATE_TIMEOUT_S = 1800.0  # wait up to 30 minutes per round
GATE_OTHER_CORES = 4.0  # other work on the host below a quarter of the cores
GATE_CONTAINER_CORES = 0.5  # all containers together below half a core while idle
MAX_ROUND_ATTEMPTS = 15  # stop after 15 attempts even if fewer rounds passed
GENERATOR_RATIO_MAX = 0.5  # store qps above half the null client's: generator-bound
RPC_RATIO_MAX = 0.5  # store qps above half the floor request's: round-trip-bound
SATURATED = 0.9  # share of a budget at which a resource is called the limiter
GIL_CORES = (0.9, 1.2)  # one core used by a thread-kind process
THREAD_PROCESS_MIN = 0.9  # thread qps at least this share of process qps rules out GIL
BANDWIDTH_SHARE = 0.8  # share of measured copy bandwidth at which a scan is bound by it
STALL_SHARE = 0.1  # pressure stall share at which memory or I/O is the limiter
# Container CPU (cgroups) above the VM processes' host CPU by more than one core: the
# split between server and other work is not consistent, and the CPU limiter says so.
VM_GAP_CORES = 1.0
BLAS_THREADS = "1"  # VECLIB_MAXIMUM_THREADS in process workers
EQUIV_MARGIN = 0.03  # equivalence margin for recall differences
MIXED_READERS = (1, 4, 16)  # smallest, middle and largest reader counts
PREFIX = "ops_"  # every collection, table, index and folder of this follow-up

# Connection settings as in lrr.bench.data (docker-compose.yml); localhost only.
POSTGRES = "host=127.0.0.1 port=55432 dbname=lrr user=lrr password=lrr-local-only"
QDRANT = {"host": "127.0.0.1", "port": 56333, "grpc_port": 56334}
QDRANT_HTTP = "http://127.0.0.1:56333"
QDRANT_CONTAINER = "lrr-qdrant-1"
PG_CONTAINER = "lrr-postgres-1"
# Names of the published benchmark's objects; no store here may use them.
PUBLISHED_NAMES = frozenset({"qdrant", "qdrant_hnsw", "qdrant_hnsw_1seg",
                             "qdrant_hnsw_4seg", "pgvector", "pgvector_hnsw",
                             "pgvector_hnsw_m32", "lexical"})
# Another follow-up uses the same two servers under this prefix at the same time, so
# its row counts may change during a run and are not checked.
OTHERS_PREFIX = "gap_"

SERVER_STORES = frozenset({"qdrant", "pgvector", "pgvector-hnsw"})
EXACT_STORES = frozenset({"numpy", "sqlite-vec", "lancedb", "pgvector"})

Op = Literal["lt", "ge", "eq", "in"]
FIELDS = ("division", "type", "severity", "year")


@dataclass(frozen=True)
class Cond:
    field: str
    op: Op
    value: int | str | tuple[str, ...]


@dataclass(frozen=True)
class Filter:
    name: str
    family: str
    target: float  # the share of chunks it was chosen to be closest to
    conds: tuple[Cond, ...]

    def definition(self) -> str:
        signs = {"lt": "<", "ge": ">=", "eq": "=", "in": "in"}
        return " and ".join(f"{c.field} {signs[c.op]} {c.value}" for c in self.conds)


# Fixed by chunk selectivity before any run, in the design.
FILTERS: tuple[Filter, ...] = (
    Filter("scope50", "scope", 0.5, (Cond("division", "lt", 200),)),
    Filter("scope10", "scope", 0.1, (Cond("division", "lt", 40),)),
    Filter("scope1", "scope", 0.01, (Cond("division", "lt", 5),)),
    Filter("type50", "type", 0.5,
           (Cond("type", "in", ("incident", "log", "meeting", "person")),)),
    Filter("type10", "type", 0.1, (Cond("type", "eq", "incident"),)),
    Filter("type1", "type", 0.01, (Cond("type", "eq", "incident"), Cond("severity", "eq", "SEV1"),
                                   Cond("year", "eq", 2023))),
    Filter("outside1", "outside", 0.01, (Cond("division", "ge", 395),)),
)
BY_NAME = {f.name: f for f in FILTERS}


def held_out_divisions(divisions: int) -> range:
    """The last tenth of the divisions (360 to 399 at XL, 4 at S)."""
    count = max(1, round(divisions * HELD_OUT_SHARE))
    return range(divisions - count, divisions)


class OpsStore(Protocol):
    """What every store of the three benchmarks offers. Row ids are chunk ids;
    `build` takes the rows in the order they are to be loaded."""

    name: str
    obj: str
    variants: tuple[str, ...]

    def fresh(self) -> None: ...
    def drop(self) -> None: ...
    def build(self, ids: np.ndarray, vectors: np.ndarray, meta: object) -> dict[str, float]: ...
    def attach(self) -> None: ...
    def use_variant(self, variant: str, f: Filter | None, probe: np.ndarray, k: int) -> None: ...
    def search(self, vector: np.ndarray, k: int, variant: str, f: Filter | None) -> list[int]: ...
    def lookup(self, ids: list[int]) -> dict[int, np.ndarray]: ...
    def exact_search(self, vector: np.ndarray, k: int) -> list[int]: ...
    def plan(self, variant: str, f: Filter | None, probe: np.ndarray) -> dict: ...
    def insert(self, ids: np.ndarray, vectors: np.ndarray, meta: object) -> None: ...
    def update(self, ids: np.ndarray, vectors: np.ndarray) -> None: ...
    def delete(self, ids: np.ndarray) -> None: ...
    def maintain(self) -> dict[str, float]: ...
    def count(self) -> int: ...
    def info(self) -> dict: ...
    def size_bytes(self) -> dict[str, int]: ...
    def durability(self) -> dict: ...
    def spec(self) -> dict: ...

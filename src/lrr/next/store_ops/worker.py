"""One worker process of the writes and concurrency benchmarks, started by
`ProcessClients` or the cross-process reader as `python -m lrr.next.store_ops.worker
<mode>`. It talks JSON lines over stdin and stdout and imports no model code.

Modes:
- `client`: open the target, say ready, wait for the window settings, run one closed
  loop and print its result with the CPU seconds it used.
- `mixed`: a client that also looks up a fixed probe of rows the writer changes, once
  a second, and counts the probes in which it saw any of them changed.
- `writer`: apply the update permutation in batches back and forth until the parent
  sends a stop line (once every reader has finished), and report the wall-clock time
  and size of every committed batch, so the parent counts only the rows written while
  the readers measured.
- `reader`: open the store, say ready, then on request report how many of the given
  rows it sees by id and through exact search.
"""

from __future__ import annotations

import json
import resource
import select
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from lrr.next.store_ops.load import client_loop, open_bundle, open_store, target_search
from lrr.next.store_ops.settings import WRITE_BATCH

PROBE_ROWS = 10  # rows of the writer's first batch each mixed reader watches
PROBE_EVERY_S = 1.0
# The writer stops on the parent's line; this cap only ends a writer whose parent never
# sends it. The parent reads every reader's answers first, which can take seconds.
WRITER_GRACE_S = 60.0


def say(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def listen() -> dict:
    line = sys.stdin.readline()
    if not line:
        raise SystemExit(0)
    return json.loads(line)


def rss_mb() -> float:
    # ru_maxrss is in bytes on macOS
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def client(job: dict, probe: bool) -> None:
    bundle = open_bundle(Path(job["bundle"]))
    search = target_search(job["target"], bundle.k)
    watched: list[int] = [int(i) for i in bundle.update[:PROBE_ROWS]]
    store = open_store(job["target"]["store"]) if probe else None
    original = {i: np.array(bundle.vectors[i]) for i in watched}
    seen = {"probes": 0, "updates_seen": 0}
    last = [time.perf_counter()]

    def probed(vector: np.ndarray) -> list[int]:
        if store is not None and time.perf_counter() - last[0] >= PROBE_EVERY_S:
            found = store.lookup(watched)
            seen["probes"] += 1
            seen["updates_seen"] += any(not np.array_equal(found[i], original[i])
                                        for i in watched if i in found)
            last[0] = time.perf_counter()
        return search(vector)

    say({"ready": True})
    window = listen()
    cpu, wall = time.process_time(), time.perf_counter()
    offset = job["client"] * len(bundle.queries) // job["clients"]
    result = client_loop(probed, bundle.queries, offset, time.perf_counter(),
                         window["warmup_s"], window["min_s"], window["min_n"], window["max_s"],
                         record=job["target"]["kind"] != "null")
    say({**result, **(seen if probe else {}), "cpu_s": time.process_time() - cpu,
         "wall_s": time.perf_counter() - wall, "rss_mb": rss_mb()})


def write_loop(update: Callable[[np.ndarray, np.ndarray], None], ids: np.ndarray,
               sources: np.ndarray, vectors: np.ndarray, batch: int,
               stop: Callable[[], bool], stamp: Callable[[], float]) -> dict:
    """Back and forth through the update permutation, so the row count and the set of
    vectors never change: forward, row ids[j] takes the vector of row sources[j];
    back, every row gets its own again. `stop` is asked before every batch, and each
    committed batch is kept as [stamp(), rows]."""
    commits: list[list[float]] = []
    written = tried = errors = 0
    failures: dict[str, int] = {}
    forward = True
    while True:
        origin = sources if forward else ids
        for begin in range(0, len(ids), batch):
            if stop():
                return {"commits": commits, "rows_written": written, "rows_tried": tried,
                        "errors": errors, "failures": failures}
            chunk = ids[begin:begin + batch]
            tried += len(chunk)
            try:
                update(chunk, np.asarray(vectors[origin[begin:begin + batch]]))
            except Exception as error:  # noqa: BLE001 - counted and reported
                errors += 1
                failures[type(error).__name__] = failures.get(type(error).__name__, 0) + 1
                continue
            commits.append([stamp(), len(chunk)])
            written += len(chunk)
        forward = not forward


def asked_to_stop() -> bool:
    """True once the parent has sent its stop line or closed stdin. select looks at the
    pipe itself; nothing follows the window line until the stop, so no line waits
    unseen in the text buffer."""
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(ready)


def writer(job: dict) -> None:
    bundle = open_bundle(Path(job["bundle"]))
    store = open_store(job["target"]["store"])
    say({"ready": True})
    window = listen()
    cap = window["warmup_s"] + window["max_s"] + WRITER_GRACE_S
    cpu, start = time.process_time(), time.perf_counter()
    result = write_loop(store.update, bundle.update, bundle.update_from, bundle.vectors,
                        WRITE_BATCH,
                        lambda: asked_to_stop() or time.perf_counter() - start >= cap,
                        time.time)
    wall = time.perf_counter() - start
    listen()  # the stop line; at end of input listen() exits
    say({**result, "wall_s": wall, "cpu_s": time.process_time() - cpu, "rss_mb": rss_mb()})


def reader(job: dict) -> None:
    from lrr.next.store_ops.writes import visibility  # writes imports no model code

    store = open_store(job["store"])
    say({"ready": True})
    while True:
        request = listen()
        if request.get("close"):
            return
        ids = [int(i) for i in request["ids"]]
        vectors = {i: np.asarray(v, dtype=np.float32)
                   for i, v in zip(ids, request["vectors"], strict=True)}
        say(visibility(store, ids, vectors, deleted=False))


def main() -> None:
    mode = sys.argv[1]
    job = listen()
    if mode == "client":
        client(job, probe=False)
    elif mode == "mixed":
        client(job, probe=True)
    elif mode == "writer":
        writer(job)
    elif mode == "reader":
        reader(job)
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()

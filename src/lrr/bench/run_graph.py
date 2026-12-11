"""Link-graph stores at one vault size: build time, size and traversal latency.
Every answer is checked against the same traversal done on a plain Python dict.

    python -m lrr.bench.run_graph --size L
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from lrr.bench import harness
from lrr.bench.graph import (
    GraphData,
    MemoryGraph,
    Neo4jGraph,
    SqliteGraph,
    reference,
    timed_load,
    two_hops,
)
from lrr.corpus import ROOT
from lrr.vault.build import SEED

STORE_DIR = ROOT / "data" / "index" / "bench"
OUT = ROOT / "results" / "raw" / "bench"
SEEDS = 200


def timed_loads(root: Path, repeats: int) -> tuple[GraphData, list[float]]:
    """The parsed vault and the seconds of every parse. The parse is repeated as often
    as the builds so its time is a median with a spread, like every other time."""
    loads = [timed_load(root) for _ in range(max(repeats, 1))]
    return loads[-1][0], [seconds for _, seconds in loads]


def run(size: str, builds: int, rounds: int) -> Path:
    data, parse_s = timed_loads(ROOT / "data" / "vault" / size, builds)
    near = reference(data)
    seeds = random.Random(SEED).sample(data.titles, min(SEEDS, len(data.titles)))

    def judge(variant: str, i: int, rows: list[str]) -> float:
        want = near[seeds[i]] if variant == "hop1" else two_hops(near, seeds[i])
        return float(set(rows) == want and len(rows) == len(want))

    base = {"size": size, "notes": len(data.titles), "links": len(data.edges),
            "queries": len(seeds), "k": 0, "parse_s": [round(v, 4) for v in parse_s],
            "quality_is": "share of answers equal to the reference traversal"}
    stores = [MemoryGraph(), SqliteGraph(STORE_DIR / size), Neo4jGraph()]
    return harness.run(OUT / f"graph__{size}.jsonl", base, stores, data, seeds, 0, judge,
                       builds, rounds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=["S", "L", "XL"], required=True)
    parser.add_argument("--builds", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    print(run(args.size, args.builds, args.rounds))


if __name__ == "__main__":
    main()

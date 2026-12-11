"""Record the machine and the versions the follow-up runs depend on.

    python -m lrr.next.environment     # writes results/environment_next.json

The published record (`results/environment.json`, written by `lrr.env`) describes the run
behind the published rows and stays as it is. This one is taken when the follow-ups run:
it holds the same fields, read at that moment, and adds the two Postgres servers that
only the BM25 follow-up uses.
"""

from __future__ import annotations

import json
from pathlib import Path

from lrr import env
from lrr.next import common

EXTRA = ("lrr-postgres-textsearch-1", "lrr-paradedb-1")
NAME = "environment_next.json"


def collect() -> dict:
    record = env.collect()
    extra = {name: env.container(name) for name in EXTRA}
    return {**record, "containers": {**record["containers"], **extra}}


def main() -> Path:
    path = common.results_root() / NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collect(), indent=2) + "\n", encoding="utf-8")
    print(path)
    return path


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Everything that needs no API key, in the order that keeps timings clean:
# storage benchmarks first, then the recall probe, then the retrieval runs.
#
#   ./scripts/run_llm_free.sh            # about two hours on an M3 Max
set -euo pipefail
cd "$(dirname "$0")/.."
quiet() { grep -vE "Warning|WARN|Loading weights|notification|ev_poll" || true; }

./scripts/bench_storage.sh 2>&1 | quiet
uv run python -m lrr.bench.probe_ann --size XL 2>&1 | quiet
uv run python -m lrr.bench.summary
./scripts/run_retrieval.sh 2>&1 | quiet
uv run python -m lrr.env

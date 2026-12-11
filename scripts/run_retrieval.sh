#!/usr/bin/env bash
# Every result that needs no LLM: the retrieval methods on each corpus, the same
# with a smaller embedding model, the methods' query latency measured in
# interleaved rounds, and what each index costs to build.
# Runs one thing at a time, because the rows carry timings.
#
#   ./scripts/run_retrieval.sh                 # everything
#   CORPORA="vault-S" ./scripts/run_retrieval.sh
#   SMALL_CORPORA="" ./scripts/run_retrieval.sh    # skip the smaller embedding model
#   LATENCY_ROUNDS=5 PER_TYPE=15 ./scripts/run_retrieval.sh   # latency settings (the defaults)
#   REPEATS=3 ./scripts/run_retrieval.sh             # index builds per corpus (the default)
#   STAGES="quality small" ./scripts/run_retrieval.sh # scores only: they do not depend on load
#   STAGES="latency index" ./scripts/run_retrieval.sh # timings only, for a quiet machine
#
# Stages: quality, small (the smaller embedding model), latency, index, summary.
# The latency rounds are LATENCY_ROUNDS, not ROUNDS: scripts/bench_storage.sh reads
# ROUNDS, and scripts/run_llm_free.sh runs both in one environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1  # progress lines reach a log file as they are printed

corpora=${CORPORA:-"vault-S vault-L vault-XL musique"}
small=${SMALL_CORPORA-"vault-S musique"}
stages=" ${STAGES:-"quality small latency index summary"} "
for stage in $stages; do
  case "$stage" in
    quality|small|latency|index|summary) ;;
    *) echo "unknown stage '$stage' (quality small latency index summary)" >&2; exit 2 ;;
  esac
done
wanted() { [[ "$stages" == *" $1 "* ]]; }
load() { uptime | sed 's/.*load averages*: //'; }

if wanted quality; then
  for corpus in $corpora; do
    echo "== retrieval $corpus bge-base ($(load))"
    uv run python -m lrr.run_retrieval --corpus "$corpus" --embedder bge-base
  done
fi
if wanted small; then
  for corpus in $small; do
    echo "== retrieval $corpus bge-small ($(load))"
    uv run python -m lrr.run_retrieval --corpus "$corpus" --embedder bge-small
  done
fi
if wanted latency; then
  for corpus in $corpora; do
    echo "== latency $corpus bge-base ($(load))"
    uv run python -m lrr.retrieval.latency --corpus "$corpus" --embedder bge-base \
      --rounds "${LATENCY_ROUNDS:-5}" --per-type "${PER_TYPE:-15}"
  done
fi
if wanted index; then
  for corpus in $corpora; do
    echo "== index build $corpus ($(load))"
    uv run python -m lrr.index_stats --corpus "$corpus" --repeats "${REPEATS:-3}"
  done
fi
if wanted summary; then
  uv run python -m lrr.summary
fi

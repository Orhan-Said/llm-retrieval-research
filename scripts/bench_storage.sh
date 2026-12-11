#!/usr/bin/env bash
# Run every storage benchmark, one after another so they do not disturb each other.
# Neo4j store files never shrink, so the graph benchmark recreates the lrr_neo4j
# volume before every Neo4j build (docker compose rm/up of the neo4j service only);
# the neo4j container must be started from this repository's docker-compose.yml.
set -euo pipefail
cd "$(dirname "$0")/.."
BUILDS="${BUILDS:-5}"
ROUNDS="${ROUNDS:-5}"
for size in ${SIZES:-S L XL}; do
  for kind in ${KINDS:-vectors lexical graph}; do
    uv run python -m "lrr.bench.run_${kind}" --size "$size" --builds "$BUILDS" --rounds "$ROUNDS" \
      2>&1 | grep -vE "Warning|WARN|Loading weights|notification"
  done
done
uptime

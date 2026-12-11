#!/usr/bin/env bash
# The downloads the follow-up experiments need, each pinned and checked. Nothing here
# is needed for the main study.
#
#   ./scripts/fetch_next.sh           # about 0.8 GB in all
#
# 1. The documentation vault of the Obsidian Tasks plugin (MIT), the real vault of
#    lrr.next.real_vault: only the docs folder, at one commit.
# 2. pg_textsearch 1.6.1 for PostgreSQL 17 on arm64 (PostgreSQL licence), the Debian
#    package that docker/postgres-textsearch/Dockerfile installs.
# 3. ParadeDB (AGPL-3.0), pinned by digest in docker-compose.yml.
# 4. intfloat/e5-base-v2 (MIT) at the revision lrr.embed pins.
#
# data/raw is not committed. On another CPU architecture, change the package name
# here and in the Dockerfile, and record the new checksum.
set -euo pipefail
cd "$(dirname "$0")/.."

TASKS_REPO=https://github.com/obsidian-tasks-group/obsidian-tasks.git
TASKS_COMMIT=57b1fcb08b3261388c667c818e1e8009ff9931e9
TEXTSEARCH_ZIP=pg-textsearch-v1.6.1-pg17-arm64.zip
TEXTSEARCH_URL=https://github.com/timescale/pg_textsearch/releases/download/v1.6.1/$TEXTSEARCH_ZIP
TEXTSEARCH_SHA256=8669cb8ef590664dea17b9628f248fa4115093b3c8b784a0fd2c032c492021df
E5_REVISION=f52bf8ec8c7124536f0efb74aca902b2995e5bcd

echo "== Tasks plugin docs at $TASKS_COMMIT"
vault=data/raw/obsidian-tasks
if [ ! -d "$vault/.git" ]; then
  mkdir -p data/raw
  git clone --quiet --filter=blob:none --sparse --no-checkout "$TASKS_REPO" "$vault"
  git -C "$vault" sparse-checkout set docs
fi
git -C "$vault" fetch --quiet --depth 1 origin "$TASKS_COMMIT"
git -C "$vault" checkout --quiet "$TASKS_COMMIT"
echo "   $(find "$vault/docs" -name '*.md' | wc -l | tr -d ' ') Markdown files"

echo "== pg_textsearch package"
mkdir -p data/raw/pg_textsearch
(
  cd data/raw/pg_textsearch
  [ -f "$TEXTSEARCH_ZIP" ] || curl --fail --silent --show-error --location -o "$TEXTSEARCH_ZIP" "$TEXTSEARCH_URL"
  echo "$TEXTSEARCH_SHA256  $TEXTSEARCH_ZIP" | shasum -a 256 --check --quiet
  unzip -o -q "$TEXTSEARCH_ZIP"
)
docker compose build --quiet postgres-textsearch

echo "== ParadeDB image"
docker compose pull --quiet paradedb

echo "== e5-base-v2 at $E5_REVISION"
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 uv run python - "$E5_REVISION" <<'PY'
import sys

from huggingface_hub import snapshot_download

snapshot_download("intfloat/e5-base-v2", revision=sys.argv[1],
                  allow_patterns=["model.safetensors", "*.json", "*.txt", "1_Pooling/*"])
PY
echo "done: docker compose up -d postgres-textsearch paradedb"

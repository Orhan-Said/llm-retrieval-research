#!/usr/bin/env bash
# Run a command from a clean copy of one commit.
#
#   scripts/pinned.sh <folder> <commit> -- <command> [arguments]
#   scripts/pinned.sh <folder> collect
#
# Every result row names the code that wrote it, and a row from a tree with uncommitted
# changes is refused. Long runs therefore start from a second checkout of one commit
# (a git worktree in <folder>), which nothing edits, while the main checkout stays free
# for other work. The copy uses the main checkout's Python environment, its ignored
# data folders (model files, caches, the large vaults) and the packages of the vault
# MCP server, which the agent arms start, and writes its results inside itself.
# `collect` copies the follow-up results back into the main checkout, where they are
# committed. It copies every follow-up file of the copy, so a copy of an older commit
# puts back the older version of any file the main checkout has replaced since. Run
# `collect` only from a copy of the current commit, and otherwise copy the run's own
# files by name.
set -euo pipefail

main="$(cd "$(dirname "$0")/.." && pwd)"
folder="${1:?folder for the pinned copy}"
shift

link_data() {
  local name
  for name in data/cache data/hf data/index data/raw data/vault/L data/vault/XL data/musique .env \
              mcp-vault/node_modules; do
    if [ -e "$main/$name" ] && [ ! -e "$folder/$name" ]; then
      mkdir -p "$(dirname "$folder/$name")"
      ln -s "$main/$name" "$folder/$name"
    fi
  done
}

if [ "${1:-}" = "collect" ]; then
  [ -d "$folder/results" ] || { echo "no results in $folder" >&2; exit 1; }
  if [ -d "$folder/results/raw/next" ]; then
    mkdir -p "$main/results/raw/next"
    rsync -a "$folder/results/raw/next/" "$main/results/raw/next/"
  fi
  find "$folder/results/summary" -maxdepth 1 -name 'next_*.csv' -exec cp -p {} "$main/results/summary/" \;
  if [ -f "$folder/results/environment_next.json" ]; then
    cp -p "$folder/results/environment_next.json" "$main/results/"
  fi
  echo "collected from $folder"
  exit 0
fi

commit="${1:?commit to pin}"
shift
[ "${1:-}" = "--" ] || { echo "usage: pinned.sh <folder> <commit> -- <command>" >&2; exit 2; }
shift

if [ ! -d "$folder" ]; then
  git -C "$main" worktree add --detach "$folder" "$commit" >/dev/null
fi
at="$(git -C "$folder" rev-parse HEAD)"
want="$(git -C "$main" rev-parse "$commit^{commit}")"
[ "$at" = "$want" ] || { echo "$folder is at $at, not at $want" >&2; exit 1; }
if [ -n "$(git -C "$folder" status --porcelain -- src uv.lock)" ]; then
  echo "$folder has changed code; a pinned copy must stay as committed" >&2
  exit 1
fi
link_data

cd "$folder"
export PYTHONPATH="$folder/src"
export PATH="$main/.venv/bin:$PATH"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "$@"

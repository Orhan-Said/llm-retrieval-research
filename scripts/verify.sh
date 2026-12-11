#!/usr/bin/env bash
# The gate run before every commit: import check, types, lint, tests, secrets scan.
set -euo pipefail
cd "$(dirname "$0")/.."
# Every entry point must import. Warnings are silenced in Python, not with grep, so a
# failed import fails the gate.
echo "== build";   uv run python -W ignore -c "import lrr.run_retrieval, lrr.retrieval.latency, lrr.run_generation, lrr.judge, lrr.summary, lrr.summary_generation, lrr.summary_answers, lrr.summary_judge, lrr.summary_costs, lrr.summary_behaviour, lrr.index_stats, lrr.env, lrr.egress, lrr.arms.kg, lrr.bench.run_vectors, lrr.bench.run_lexical, lrr.bench.run_graph, lrr.bench.probe_ann, lrr.bench.summary, lrr.vault.build, lrr.vault.questions, lrr.musique, lrr.report.build, lrr.report.readme"
# The follow-up experiments (src/lrr/next), one line per package as it lands.
uv run python -W ignore -c "import lrr.next.common, lrr.next.environment"
uv run python -W ignore -c "import lrr.next.router.run, lrr.next.router.latency, lrr.next.router.summary"
uv run python -W ignore -c "import lrr.next.link_rank.run, lrr.next.link_rank.summary"
uv run python -W ignore -c "import lrr.next.judge_cal.sample, lrr.next.judge_cal.ingest, lrr.next.judge_cal.summary, lrr.next.judge_cal.demo"
uv run python -W ignore -c "import lrr.next.same_subject.run, lrr.next.same_subject.summary, lrr.next.same_subject.vectors"
uv run python -W ignore -c "import lrr.next.embed_gap.run, lrr.next.embed_gap.summary"
uv run python -W ignore -c "import lrr.next.global_q.questions, lrr.next.global_q.communities, lrr.next.global_q.coverage, lrr.next.global_q.costs, lrr.next.global_q.summary_nollm, lrr.next.global_q.stage, lrr.next.global_q.summary"
uv run python -W ignore -c "import lrr.next.real_vault.protocol, lrr.next.real_vault.run, lrr.next.real_vault.final, lrr.next.real_vault.summary"
uv run python -W ignore -c "import lrr.next.pg_bm25.quality, lrr.next.pg_bm25.timed, lrr.next.pg_bm25.summary"
uv run python -W ignore -c "import lrr.next.store_ops.run_filtered, lrr.next.store_ops.run_writes, lrr.next.store_ops.run_concurrency, lrr.next.store_ops.summary_filtered, lrr.next.store_ops.summary_ops"
echo "== types";   uv run pyright src 2>&1 | tail -15
echo "== lint";    uv run ruff check src tests
echo "== tests";   uv run pytest --cov=lrr --cov-report=term 2>&1 | tail -30
if [ -d mcp-vault/node_modules ]; then
  echo "== mcp-vault types"; (cd mcp-vault && npx tsc --noEmit)
  echo "== mcp-vault tests"; (cd mcp-vault && npx playwright test 2>&1 | tail -4)
else
  echo "== mcp-vault: skipped, run 'npm ci' in mcp-vault first"
fi
if [ -d report/node_modules ] && [ -f results/report/index.html ]; then
  echo "== report page"; uv run python -m lrr.report.build | tail -1
  (cd report && npx playwright test 2>&1 | tail -4)
else
  echo "== report page: skipped, needs results on disk and 'npm ci' in report"
fi
# Result rows, summaries and the built page are scanned too: an API error text can
# carry a key into them. data/ holds only generated notes and a public dataset.
echo "== secrets"
if grep -rnE "\bsk-[A-Za-z0-9_-]{20,}|api[_-]?key[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_-]{16,}|Bearer [A-Za-z0-9._-]{20,}" \
    --include="*.py" --include="*.ts" --include="*.js" --include="*.mjs" --include="*.json" --include="*.jsonl" \
    --include="*.csv" --include="*.html" --include="*.j2" --include="*.md" --include="*.toml" --include="*.yml" \
    --include="*.yaml" --include="*.sh" . \
    --exclude-dir=.venv --exclude-dir=node_modules --exclude-dir=data --exclude-dir=.git \
    --exclude=package-lock.json --exclude=uv.lock | cut -c1-160; then
  echo "possible secret found"; exit 1
else
  echo "none"
fi

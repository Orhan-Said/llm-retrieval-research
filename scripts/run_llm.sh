#!/usr/bin/env bash
# The paid runs: answers from the generator, then Ragas scores from a judge of
# another vendor. Every stage needs a spend cap and can be resumed: questions that
# already have an answer are not paid for twice.
#
#   ./scripts/run_llm.sh pilot                 # 10 questions an arm, one repeat ($0.99 in all)
#   MAX_USD=2  ./scripts/run_llm.sh graph      # knowledge-graph triples for the kg_rag arm
#   MAX_USD=15 ./scripts/run_llm.sh answers    # every arm, three repeats, both corpora
#   MAX_USD=6  ./scripts/run_llm.sh judge      # Ragas on repeat 0, plus the agreement sample
#
# MAX_USD is split between the stage's runs (answers: 70% vault, 30% public set;
# judge: 60%, 30% and 10% for the second judge), and each run enforces its own share.
#
# An answer run (lrr.run_generation) or judge run (lrr.judge) that stops at its
# spend cap with questions or rows left exits with status 3 after one line that
# names how many of which arms were skipped. set -e then stops the script there, in
# every stage, before the next run and before the summaries, so no table is written
# from a partial run without notice. The graph run (lrr.arms.kg) does not do this:
# it ends with status 0 at its cap, and the stage goes on.
#
# To resume the answers or judge stage, run it again with a higher MAX_USD: the
# cap counts what the stage's files already record, and finished questions and
# graded metrics are not paid for twice. The same MAX_USD stops at once. The pilot
# cannot be resumed this way: its caps are fixed, so running it again stops at the
# same cap. Run the command that stopped, and the pilot commands after it, by hand
# with a higher --max-usd, or go on to the answers and judge stages, which write
# the same files and count the pilot's spend. To look at partial results anyway,
# run the two summary modules at the end of this script by hand; their `complete`
# column says which arms, and which question groups, are short.
#
# The pilot's caps are fixed: graph $0.10, vault answers $0.44, public-set answers
# $0.30 and judge $0.15, $0.99 in all. It runs the agent arms first (agentic_search,
# agentic_vault and agentic_hybrid on the vault, agentic_hybrid on the public set):
# they are what the pilot is for, and they reserve the most per question (about
# $0.084 against $0.008 to $0.026 for the others, lrr.estimates), so they would be
# the ones cut if they came last. The graph and judge caps were not lowered: by the
# same rule as lrr.estimates (every call writes its full max_tokens), 20 graph chunks
# can cost up to $0.16 and 10 judged rows up to $0.71 (dense) or $0.45
# (agentic_vault), so neither fits even the caps kept; the vault share was lowered
# instead to keep the total under $1.
#
# Answer runs (lrr.run_generation): a run's share caps the spend recorded in the
# output files of the arms and repeats it names, earlier invocations and failed
# questions included, so resuming with the same MAX_USD does not spend the share
# again. The pilot writes the same files, so its spend counts against the answers
# stage. A question starts only if a reservation for it fits under the share
# beside the ones in flight; a question that costs more than it reserved can take
# the total past the share by that excess. Questions start in turns over the
# question types and families (lrr.sampling), so a stop at the cap leaves a
# balanced slice; the pilot's --limit picks the first 10 of that order.
#
# kg_rag refuses a knowledge graph that does not cover every chunk of the index
# (the pilot builds 20 chunks and leaves kg_rag out of its answers), so run the
# graph stage to the end before answers; lrr.run_generation --partial-graph is for
# a pilot that wants kg_rag anyway, and its rows then say the graph was partial.
#
# Judge runs (lrr.judge) cap the same way: a run's share caps the spend recorded
# in its judge files (corpus, repeat, judge model, arms named), failed attempts
# included, and a row starts only if its reservation fits. A rerun grades only
# the metrics that have no result yet, at most three attempts each. The judge's
# --limit takes a fixed sample of answerable questions stratified by type, family
# and subtype, the same questions in every arm (the agreement sample below).
#
# Graph runs (lrr.arms.kg) still cap only what one invocation spends: they check
# the cap before each chunk, so work in flight can pass it, and a rerun starts
# from zero again.
#
# Both keys are read from .env first and win over a different value exported in
# the shell. The judge's client is pinned to https://api.openai.com/v1; a base URL,
# extra headers, organization or project exported in the shell are not used.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?"usage: run_llm.sh pilot|graph|answers|judge"}
[ -f .env ] || { echo "no .env: copy .env.example and add the two API keys" >&2; exit 2; }

VAULT_ARMS=${VAULT_ARMS:-"closed_book long_context bm25 dense hybrid hybrid_rerank parent_doc hyde multi_query graph_expand graph_ppr kg_rag agentic_search agentic_vault agentic_hybrid text2sql"}
PUBLIC_ARMS=${PUBLIC_ARMS:-"closed_book bm25 dense hybrid hybrid_rerank parent_doc hyde multi_query agentic_hybrid"}
JUDGED_VAULT=${JUDGED_VAULT:-"long_context bm25 dense hybrid hybrid_rerank parent_doc hyde multi_query graph_expand graph_ppr kg_rag agentic_search agentic_vault agentic_hybrid"}
JUDGED_PUBLIC=${JUDGED_PUBLIC:-"bm25 dense hybrid hybrid_rerank hyde multi_query agentic_hybrid"}
share() { awk -v total="$MAX_USD" -v part="$1" 'BEGIN { printf "%.2f", total * part }'; }
# The arms given, agent arms first and in the order given; the pilot's run order.
agents_first() {
  local front="" back="" arm
  for arm in "$@"; do
    case $arm in
      agentic_*) front="$front $arm" ;;
      *) back="$back $arm" ;;
    esac
  done
  # shellcheck disable=SC2086 # word splitting trims the leading spaces
  echo $front $back
}
# word splitting of the arm lists is intended
# shellcheck disable=SC2046,SC2086
case "$stage" in
  pilot)
    uv run python -m lrr.arms.kg --corpus vault-S --limit 20 --max-usd 0.10
    uv run python -m lrr.run_generation --corpus vault-S --repeats 1 --limit 10 --max-usd 0.44 \
      --arms $(agents_first ${VAULT_ARMS/kg_rag/})
    uv run python -m lrr.run_generation --corpus musique --repeats 1 --limit 10 --max-usd 0.30 \
      --arms $(agents_first $PUBLIC_ARMS)
    uv run python -m lrr.judge --corpus vault-S --repeat 0 --limit 10 --max-usd 0.15 \
      --arms dense agentic_vault
    ;;
  graph)
    uv run python -m lrr.arms.kg --corpus vault-S --max-usd "${MAX_USD:?set MAX_USD}"
    ;;
  answers)
    : "${MAX_USD:?set MAX_USD}"
    uv run python -m lrr.run_generation --corpus vault-S --repeats "${REPEATS:-3}" \
      --max-usd "$(share 0.7)" --arms $VAULT_ARMS
    uv run python -m lrr.run_generation --corpus musique --repeats "${REPEATS:-3}" \
      --max-usd "$(share 0.3)" --arms $PUBLIC_ARMS
    ;;
  judge)
    : "${MAX_USD:?set MAX_USD}"
    uv run python -m lrr.judge --corpus vault-S --repeat 0 --max-usd "$(share 0.6)" --arms $JUDGED_VAULT
    uv run python -m lrr.judge --corpus musique --repeat 0 --max-usd "$(share 0.3)" --arms $JUDGED_PUBLIC
    uv run python -m lrr.judge --corpus vault-S --repeat 0 --limit 40 --judge gpt-5.4-mini \
      --max-usd "$(share 0.1)" --arms dense hybrid_rerank agentic_vault
    ;;
  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
uv run python -m lrr.summary_generation
uv run python -m lrr.summary_judge
uv run python -m lrr.summary_answers

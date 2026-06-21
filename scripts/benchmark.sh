#!/usr/bin/env bash
# Benchmark SIEVE against baselines on a frozen Claude target (EM/F1 vs. gold).
# Answers are cached to results/answer_cache.json, so reruns are free.
# Key is read from .env (ANTHROPIC_API_KEY). See docs/RESULTS.md.
#
# Prereq:  uv pip install -e ".[api,ml]"
#          python -m sieve.reranker --device cuda    # train the reranker first
#
# Usage:   bash scripts/benchmark.sh [TASK] [LIMIT] [WORKERS]
#   bash scripts/benchmark.sh hotpotqa 100 8   # the long-context regime (recommended)
#   bash scripts/benchmark.sh squad 100 8      # short context (truncation wins here)
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${1:-hotpotqa}"
LIMIT="${2:-100}"
WORKERS="${3:-8}"
OUT="results/bench_${TASK}.csv"

uv run python -m eval.harness --task "$TASK" --limit "$LIMIT" \
  --target anthropic --workers "$WORKERS" \
  --methods full sieve_rerank sieve_sentence summarization per_token_threshold truncation \
  --budgets 0.1 0.2 0.35 0.5 \
  --reranker-checkpoint checkpoints/reranker \
  --summarize --out "$OUT"

uv run python -m eval.plots "$OUT"
echo "==> Done. CSV: ${OUT} | plots: results/plot_*.png | cache: results/answer_cache.json"

#!/usr/bin/env bash
# One-shot: train the context-aware sentence labeler on a RunPod GPU (>=24 GB).
# Uses the RunPod PyTorch image's torch (does NOT reinstall it). No API key needed
# — only the public HotpotQA dataset. Run from the repo root after uploading it.
#
#   bash scripts/train_context_pod.sh           # defaults: 5000 docs, 2 epochs, batch 16
#   bash scripts/train_context_pod.sh 3000 2 8  # LIMIT EPOCHS BATCH (drop batch if OOM)
set -euo pipefail
cd "$(dirname "$0")/.."

LIMIT="${1:-5000}"
EPOCHS="${2:-2}"
BATCH="${3:-4}"
MAXLEN="${4:-1536}"                                  # covers most HotpotQA docs
export HF_HOME="${HF_HOME:-/workspace/hf}"          # cache datasets/models on the volume
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"  # reduce fragmentation OOMs

echo "==> Python / torch / GPU"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"

echo "==> Install deps (core + transformers/datasets) — keeping the image's torch"
pip install -q -e .                 # core pkg only (no torch in deps)
pip install -q "transformers>=4.48" datasets   # ModernBERT needs transformers>=4.48

echo "==> Train context-aware labeler (limit=$LIMIT epochs=$EPOCHS batch=$BATCH maxlen=$MAXLEN)"
python -m sieve.context_reranker --limit "$LIMIT" --epochs "$EPOCHS" --batch-size "$BATCH" \
  --max-length "$MAXLEN" --device cuda --out checkpoints/context_reranker

echo "==> Sanity: generalization on held-out SQuAD (free, no API)"
python scripts/check_generalization.py --context-reranker checkpoints/context_reranker --task squad --limit 300

echo
echo "==> DONE. Checkpoint at: checkpoints/context_reranker/"
echo "    Download that folder to your laptop's checkpoints/ via the RunPod file browser,"
echo "    then benchmark locally (needs ANTHROPIC_API_KEY in .env):"
echo "      python scripts/bench_adaptive.py --task hotpotqa --limit 100 \\"
echo "        --context-reranker checkpoints/context_reranker --thresholds 0.2 0.4 0.6 0.8 \\"
echo "        --out results/context_hotpot.csv"

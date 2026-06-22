"""Adaptive (budget-free) SIEVE: keep every sentence the reranker scores above a
threshold tau, scored through the same Claude harness. Sweeps tau and records the
ACTUAL kept-ratio, so rows merge into a SIEVE/Bear-2 CSV and plot on the same axes.

Tests the hypothesis from the reranker's inverted-U Pareto: a per-example
relevance threshold should beat a fixed token budget (each doc keeps ~its own
supporting set).

Usage:
  python scripts/bench_adaptive.py --task hotpotqa --limit 100 \
      --thresholds 0.2 0.4 0.6 0.8 --out results/adaptive_hotpot.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import data, metrics                       # noqa: E402
from eval.answerer import build_answerer             # noqa: E402
from eval.harness import FIELDS                      # noqa: E402
from sieve.compress import Compressor, CompressConfig  # noqa: E402
from sieve.tokenization import tokenize              # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Adaptive (threshold) SIEVE benchmark")
    p.add_argument("--task", default="hotpotqa")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.4, 0.6, 0.8])
    p.add_argument("--reranker", default=None, help="per-sentence cross-encoder checkpoint")
    p.add_argument("--context-reranker", default=None, help="single-pass context-aware checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--target", default="anthropic")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="results/adaptive_hotpot.csv")
    args = p.parse_args()

    examples = data.load(args.task, args.limit)
    answerer = build_answerer(args.target)
    primary = (metrics.PRIMARY_METRIC.get(args.task, "f1")
               if type(getattr(answerer, "inner", answerer)).__name__ != "ExtractiveAnswerer"
               else "answer_recall")

    # Phase 1 — compress (GPU reranker, sequential: cheap and avoids torch contention).
    if not (args.reranker or args.context_reranker):
        args.reranker = "checkpoints/reranker"
    compressors = {
        t: Compressor(CompressConfig(
            reranker_checkpoint=args.reranker,
            context_reranker_checkpoint=args.context_reranker,
            reranker_device=args.device, relevance_threshold=t))
        for t in args.thresholds
    }
    jobs = []
    for ex in examples:
        for t in args.thresholds:
            r = compressors[t].compress(ex.context, ex.query)
            jobs.append({"ex": ex, "tau": t, "compressed": r.text,
                         "kept": r.tokens_kept, "total": r.tokens_total})
    print(f"[adaptive] compressed {len(jobs)} (example x tau); answering (workers={args.workers})")

    # Phase 2 — answer with the cached Claude target, in parallel.
    def _answer(job):
        return answerer.answer(job["compressed"], job["ex"].query)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        preds = list(pool.map(_answer, jobs))
    if hasattr(answerer, "flush"):
        answerer.flush()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for job, pred in zip(jobs, preds):
            ex = job["ex"]
            em = metrics.best_over_golds(metrics.exact_match, pred, ex.golds)
            f1 = metrics.best_over_golds(metrics.f1, pred, ex.golds)
            rec = max(metrics.answer_recall(job["compressed"], g) for g in ex.golds)
            w.writerow({
                "task": args.task, "method": "sieve_adaptive", "budget_ratio": round(job["tau"], 3),
                "example_id": ex.id, "em": round(em, 4), "f1": round(f1, 4),
                "answer_recall": round(rec, 4),
                "score": round({"em": em, "f1": f1, "answer_recall": rec}[primary], 4),
                "tokens_kept": job["kept"], "tokens_total": job["total"],
                "ratio": round(job["kept"] / job["total"], 4) if job["total"] else 0.0,
                "latency_ms": 0.0,
            })
    print(f"[adaptive] -> {args.out} ({len(jobs)} rows)")


if __name__ == "__main__":
    main()

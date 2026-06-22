"""Head-to-head: Bear-2 vs. SIEVE, scored through the SAME harness.

Bear-2 is query-agnostic and aggressiveness-driven (no token budget), so we sweep
aggressiveness and record the ACTUAL kept-ratio. Output rows use the harness CSV
schema (method="bear2", budget_ratio=aggressiveness, ratio=actual), so they merge
into a SIEVE benchmark CSV and plot on the same quality-vs-ratio axes.

Two phases: (1) compress with Bear-2 at low concurrency with incremental caching
and skip-on-failure (its API rate-limits); (2) answer with the cached Claude target
in parallel. Both Bear-2 outputs and Claude answers are cached -> reruns are free.

Usage:
  python scripts/bench_bear2.py --task hotpotqa --limit 100 \
      --aggressiveness 0.2 0.4 0.6 0.8 0.9 --out results/bear2_hotpot.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import data, metrics                       # noqa: E402
from eval.answerer import build_answerer             # noqa: E402
from eval.bear2 import Bear2Compressor               # noqa: E402
from eval.harness import FIELDS                      # noqa: E402
from sieve.tokenization import tokenize              # noqa: E402

_CACHE = "results/bear2_cache.json"


def main() -> None:
    p = argparse.ArgumentParser(description="Bear-2 vs SIEVE head-to-head")
    p.add_argument("--task", default="hotpotqa")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--aggressiveness", nargs="+", type=float, default=[0.2, 0.4, 0.6, 0.8, 0.9])
    p.add_argument("--model", default="bear-2")
    p.add_argument("--target", default="anthropic")
    p.add_argument("--bear-workers", type=int, default=3, help="concurrency for Bear-2 (rate-limited)")
    p.add_argument("--answer-workers", type=int, default=8)
    p.add_argument("--out", default="results/bear2.csv")
    args = p.parse_args()

    examples = data.load(args.task, args.limit)
    bear = Bear2Compressor(model=args.model)
    cache = json.load(open(_CACHE, encoding="utf-8")) if os.path.exists(_CACHE) else {}
    lock = threading.Lock()

    def key(text, agg):
        return hashlib.sha1(f"{args.model}\x00{agg}\x00{text}".encode()).hexdigest()

    # Phase 1 — compress with Bear-2 (gentle concurrency, cached, skip failures).
    jobs = [(ex, agg) for ex in examples for agg in args.aggressiveness]
    todo = [(ex, agg) for ex, agg in jobs if key(ex.context, agg) not in cache]
    print(f"[bear2] {len(jobs)} jobs, {len(todo)} uncached -> compressing with Bear-2 "
          f"(workers={args.bear_workers})")

    def do_compress(job):
        ex, agg = job
        try:
            out = bear.compress(ex.context, agg)
        except Exception as e:
            print(f"[bear2] skip {ex.id}@{agg}: {type(e).__name__} {str(e)[:80]}")
            return None
        with lock:
            cache[key(ex.context, agg)] = out
        return True

    from concurrent.futures import ThreadPoolExecutor

    done = 0
    with ThreadPoolExecutor(max_workers=args.bear_workers) as pool:
        for r in pool.map(do_compress, todo):
            done += 1
            if done % 25 == 0:
                with lock:
                    json.dump(cache, open(_CACHE, "w", encoding="utf-8"))  # incremental save
    json.dump(cache, open(_CACHE, "w", encoding="utf-8"))

    # Phase 2 — answer with the (cached) Claude target, in parallel.
    answerer = build_answerer(args.target)
    primary = (metrics.PRIMARY_METRIC.get(args.task, "f1")
               if type(getattr(answerer, "inner", answerer)).__name__ != "ExtractiveAnswerer"
               else "answer_recall")
    ready = [(ex, agg) for ex, agg in jobs if key(ex.context, agg) in cache]

    def do_answer(job):
        ex, agg = job
        comp = cache[key(ex.context, agg)]
        pred = answerer.answer(comp, ex.query)
        return ex, agg, comp, pred

    print(f"[bear2] answering {len(ready)} compressed prompts (workers={args.answer_workers})")
    with ThreadPoolExecutor(max_workers=args.answer_workers) as pool:
        results = list(pool.map(do_answer, ready))
    if hasattr(answerer, "flush"):
        answerer.flush()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for ex, agg, comp, pred in results:
            total, kept = len(tokenize(ex.context)), len(tokenize(comp))
            em = metrics.best_over_golds(metrics.exact_match, pred, ex.golds)
            f1 = metrics.best_over_golds(metrics.f1, pred, ex.golds)
            rec = max(metrics.answer_recall(comp, g) for g in ex.golds)
            w.writerow({
                "task": args.task, "method": "bear2", "budget_ratio": round(agg, 3),
                "example_id": ex.id, "em": round(em, 4), "f1": round(f1, 4),
                "answer_recall": round(rec, 4),
                "score": round({"em": em, "f1": f1, "answer_recall": rec}[primary], 4),
                "tokens_kept": kept, "tokens_total": total,
                "ratio": round(kept / total, 4) if total else 0.0, "latency_ms": 0.0,
            })
    print(f"[bear2] -> {args.out} ({len(results)} rows)")


if __name__ == "__main__":
    main()

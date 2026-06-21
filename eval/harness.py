"""Eval harness — compress with every method across budgets, answer, score -> CSV.

For each (example, method, budget): compress the context, feed it to the target
(a frozen LLM, or the offline extractive proxy), score the answer, log a row.
The CSV feeds plots.py. Answers are cached, so reruns are free.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass, field

from . import data, metrics
from .answerer import build_answerer
from .baselines import build_method

FIELDS = [
    "task", "method", "budget_ratio", "example_id",
    "em", "f1", "answer_recall", "score",
    "tokens_kept", "tokens_total", "ratio", "latency_ms",
]


@dataclass
class HarnessConfig:
    task: str = "toy"
    budgets: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.35, 0.5])
    methods: list[str] = field(
        default_factory=lambda: ["full", "sieve_rerank", "sieve_sentence", "summarization", "truncation"]
    )
    target: str = "extractive"             # extractive | anthropic | openai
    answer_model: str | None = None
    limit: int | None = 100
    out_csv: str = "results/runs.csv"
    reranker_checkpoint: str | None = None
    workers: int = 1                       # parallel answerer calls (raise for API targets)
    cache: bool = True


def _count_tokens(text: str) -> int:
    from sieve.tokenization import tokenize

    return len(tokenize(text))


def run(config: HarnessConfig) -> str:
    examples = data.load(config.task, config.limit)
    answerer = build_answerer(config.target, model=config.answer_model, cache=config.cache)
    if config.reranker_checkpoint:
        print(f"[harness] reranker checkpoint={config.reranker_checkpoint}")
    method_fns = {m: build_method(m, config.reranker_checkpoint) for m in config.methods}

    # The offline extractive target returns whole sentences, so F1 is a weak proxy;
    # score on answer-survival there. With a real LLM, score on the task metric.
    using_llm = type(getattr(answerer, "inner", answerer)).__name__ != "ExtractiveAnswerer"
    primary = metrics.PRIMARY_METRIC.get(config.task, "f1") if using_llm else "answer_recall"

    # Phase 1 — compress every (example, method, budget). Fast, CPU.
    jobs: list[dict] = []
    for ex in examples:
        total = _count_tokens(ex.context)
        for method in config.methods:
            fn = method_fns[method]
            for ratio in config.budgets:
                budget = max(1, round(total * ratio))
                try:
                    compressed = fn(ex.context, ex.query, budget)
                except NotImplementedError:
                    continue
                jobs.append({"ex": ex, "method": method, "ratio": ratio,
                             "total": total, "compressed": compressed})

    # Phase 2 — answer (the slow part). Parallelize for API targets.
    def _answer(job):
        t0 = time.perf_counter()
        pred = answerer.answer(job["compressed"], job["ex"].query)
        return pred, (time.perf_counter() - t0) * 1000

    print(f"[harness] {len(jobs)} jobs; target={config.target} workers={config.workers}")
    if config.workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            answers = list(pool.map(_answer, jobs))
    else:
        answers = [_answer(j) for j in jobs]
    if hasattr(answerer, "flush"):
        answerer.flush()

    # Phase 3 — score + write.
    os.makedirs(os.path.dirname(config.out_csv) or ".", exist_ok=True)
    with open(config.out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for job, (pred, latency_ms) in zip(jobs, answers):
            ex, total, compressed = job["ex"], job["total"], job["compressed"]
            em = metrics.best_over_golds(metrics.exact_match, pred, ex.golds)
            f1 = metrics.best_over_golds(metrics.f1, pred, ex.golds)
            rec = max(metrics.answer_recall(compressed, g) for g in ex.golds)
            score = {"em": em, "f1": f1, "answer_recall": rec}[primary]
            kept = _count_tokens(compressed)
            writer.writerow({
                "task": config.task, "method": job["method"],
                "budget_ratio": round(job["ratio"], 3), "example_id": ex.id,
                "em": round(em, 4), "f1": round(f1, 4),
                "answer_recall": round(rec, 4), "score": round(score, 4),
                "tokens_kept": kept, "tokens_total": total,
                "ratio": round(kept / total, 4) if total else 0.0,
                "latency_ms": round(latency_ms, 3),
            })
    print(f"[harness] task={config.task} examples={len(examples)} primary={primary} "
          f"-> {config.out_csv} ({len(jobs)} rows)")
    return config.out_csv


def summarize(csv_path: str) -> None:
    """Print a method x budget mean-score table."""
    import collections

    agg = collections.defaultdict(lambda: [0.0, 0.0, 0])
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cell = agg[(r["method"], r["budget_ratio"])]
            cell[0] += float(r["score"])
            cell[1] += float(r["ratio"])
            cell[2] += 1
    methods = sorted({m for m, _ in agg})
    budgets = sorted({b for _, b in agg}, key=float)
    print("\nmean score  (actual kept-ratio in parens)")
    print("method".ljust(22) + "".join(f"B={b:<10}" for b in budgets))
    for m in methods:
        cells = []
        for b in budgets:
            if (m, b) in agg:
                s, rr, n = agg[(m, b)]
                cells.append(f"{s/n:.2f}({rr/n:.2f})".ljust(12))
            else:
                cells.append("-".ljust(12))
        print(m.ljust(22) + "".join(cells))


def main() -> None:
    p = argparse.ArgumentParser(description="SIEVE eval harness")
    p.add_argument("--task", default="toy", help="toy | squad | hotpotqa")
    p.add_argument("--budgets", nargs="+", type=float, default=None)
    p.add_argument("--methods", nargs="+", default=None)
    p.add_argument("--target", default="extractive", help="extractive | anthropic | openai")
    p.add_argument("--answer-model", default=None, help="specific target model id")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--out", default="results/runs.csv")
    p.add_argument("--reranker-checkpoint", default=None,
                   help="trained sentence cross-encoder for the sieve_rerank method")
    p.add_argument("--workers", type=int, default=1, help="parallel answerer calls (raise for API)")
    p.add_argument("--no-cache", action="store_true", help="disable the on-disk answer cache")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()

    cfg = HarnessConfig(
        task=args.task,
        budgets=args.budgets or HarnessConfig().budgets,
        methods=args.methods or HarnessConfig().methods,
        target=args.target,
        answer_model=args.answer_model,
        limit=args.limit,
        out_csv=args.out,
        reranker_checkpoint=args.reranker_checkpoint,
        workers=args.workers,
        cache=not args.no_cache,
    )
    path = run(cfg)
    if args.summarize:
        summarize(path)


if __name__ == "__main__":
    main()

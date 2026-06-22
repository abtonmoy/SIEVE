"""Free generalization check: does a reranker rank the answer-bearing sentence
highly on a held-out dataset it was NOT trained on? No LLM/API — pure ranking.

Works for both the per-sentence cross-encoder (``reranker.py``) and the single-pass
context-aware labeler (``context_reranker.py``). Default dataset is SQuAD (a
different distribution from the HotpotQA training data).

Usage:
  python scripts/check_generalization.py --reranker checkpoints/reranker
  python scripts/check_generalization.py --context-reranker checkpoints/context_reranker
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.data import load                       # noqa: E402
from sieve.segment import segment                # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Reranker generalization (answer-sentence recall)")
    p.add_argument("--reranker", default=None, help="per-sentence cross-encoder checkpoint")
    p.add_argument("--context-reranker", default=None, help="context-aware labeler checkpoint")
    p.add_argument("--task", default="squad")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    if args.context_reranker:
        from sieve.context_reranker import ContextReranker

        rr = ContextReranker(args.context_reranker, args.device)
        score = lambda q, ctx, spans: rr.score_spans(q, ctx, spans)
        label = f"context-reranker ({args.context_reranker})"
    elif args.reranker:
        from sieve.reranker import SentenceReranker

        rr = SentenceReranker(args.reranker, args.device)
        score = lambda q, ctx, spans: rr.score_pairs(q, [s.text for s in spans])
        label = f"cross-encoder ({args.reranker})"
    else:
        raise SystemExit("pass --reranker or --context-reranker")

    examples = load(args.task, args.limit)
    top1 = top3 = lex1 = n = 0
    for e in examples:
        spans = segment(e.context, "sentence")
        if len(spans) < 2:
            continue
        gold = e.golds[0].lower()
        gidx = [i for i, sp in enumerate(spans) if gold in sp.text.lower()]
        if not gidx:
            continue
        n += 1
        sc = score(e.query, e.context, spans)
        order = sorted(range(len(spans)), key=lambda i: sc[i], reverse=True)
        top1 += order[0] in gidx
        top3 += any(o in gidx for o in order[:3])
        q = {w.lower() for w in re.findall(r"\w+", e.query)}
        lo = sorted(range(len(spans)),
                    key=lambda i: len(q & {w.lower() for w in re.findall(r"\w+", spans[i].text)}),
                    reverse=True)
        lex1 += lo[0] in gidx

    print(f"\nGeneralization on {args.task} (held-out), n={n}")
    print(f"  {label}")
    print(f"    recall@1 = {top1/n:.3f}   recall@3 = {top3/n:.3f}")
    print(f"  lexical query-overlap baseline")
    print(f"    recall@1 = {lex1/n:.3f}")


if __name__ == "__main__":
    main()

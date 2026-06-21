"""Compression methods for the harness.

Each method is a callable ``(context, query, budget_tokens) -> kept_text`` so all
are comparable on the quality-vs-tokens plane.

  full                — uncompressed (quality ceiling).
  truncation          — keep the first B tokens (the baseline that wins on short
                        context, collapses on long/multi-hop).
  per_token_threshold — keep the top-B tokens by lexical score (token-level
                        deletion — the primitive that loses everywhere).
  summarization       — keep whole sentences ranked by query-term overlap.
  summarization_noq   — query-agnostic sentence centrality (TextRank-ish).
  sieve_sentence      — span SIEVE with the lexical query-hit scorer.
  sieve_sentence_noq  — span SIEVE, query off (the query-conditioning ablation).
  sieve_rerank        — span SIEVE with the trained cross-encoder reranker (the win).
"""

from __future__ import annotations

import math
import re
from typing import Callable

from sieve.compress import CompressConfig, Compressor
from sieve.scorer import LexicalScorer
from sieve.segment import segment
from sieve.select import _char_ngrams
from sieve.tokenization import detokenize, tokenize

# A method is: (context, query, budget_tokens) -> kept_text
Method = Callable[[str, "str | None", int], str]

_STOP = {"the", "a", "an", "is", "are", "of", "to", "in", "on", "for", "and", "or", "what", "how"}


def full(context: str, query: str | None, budget: int) -> str:
    return context


def make_truncation() -> Method:
    def _fn(context: str, query: str | None, budget: int) -> str:
        toks = tokenize(context)
        return detokenize(context, toks, [i < budget for i in range(len(toks))])

    return _fn


def make_per_token_threshold(use_query: bool = True) -> Method:
    """Token-level deletion: keep the top-B tokens by lexical keep-prob."""
    scorer = LexicalScorer()

    def _fn(context: str, query: str | None, budget: int) -> str:
        scored = scorer.score(context, query if use_query else None)
        order = sorted(range(len(scored)), key=lambda i: scored[i].keep_prob, reverse=True)[:budget]
        keep = [False] * len(scored)
        for i in order:
            keep[i] = True
        return detokenize(context, [s.token for s in scored], keep)

    return _fn


def make_sieve(
    use_query: bool = True,
    granularity: str = "sentence",
    reranker_checkpoint: str | None = None,
    reranker_device: str = "cuda",
) -> Method:
    comp = Compressor(
        CompressConfig(
            use_query=use_query,
            granularity=granularity,
            reranker_checkpoint=reranker_checkpoint,
            reranker_device=reranker_device,
        )
    )

    def _fn(context: str, query: str | None, budget: int) -> str:
        return comp.compress(context, query, budget).text

    return _fn


def make_summarization() -> Method:
    """Keep whole sentences ranked by query-term overlap, until the budget fills."""

    def _terms(t: str) -> set[str]:
        return {w.lower() for w in re.findall(r"\w+", t) if w.lower() not in _STOP}

    def _fn(context: str, query: str | None, budget: int) -> str:
        qterms = _terms(query or "")
        spans = segment(context, "sentence")
        ranked = sorted(range(len(spans)), key=lambda i: (len(qterms & _terms(spans[i].text)), -i), reverse=True)
        return _fill(context, spans, ranked, budget)

    return _fn


def make_summarization_central() -> Method:
    """Query-agnostic extractive summarizer: rank sentences by centrality."""

    def _vec(s: str) -> dict:
        g = _char_ngrams(s.lower(), 3)
        n = math.sqrt(sum(v * v for v in g.values())) or 1.0
        return {k: v / n for k, v in g.items()}

    def _fn(context: str, query: str | None, budget: int) -> str:
        spans = segment(context, "sentence")
        if not spans:
            return ""
        vecs = [_vec(sp.text) for sp in spans]
        cent = []
        for i, vi in enumerate(vecs):
            tot = 0.0
            for j, vj in enumerate(vecs):
                if i == j:
                    continue
                small, large = (vi, vj) if len(vi) <= len(vj) else (vj, vi)
                tot += sum(w * large.get(g, 0.0) for g, w in small.items())
            cent.append(tot)
        ranked = sorted(range(len(spans)), key=lambda i: cent[i], reverse=True)
        return _fill(context, spans, ranked, budget)

    return _fn


def _fill(context, spans, ranked, budget) -> str:
    """Greedily keep ranked spans (in original order) until the budget fills."""
    costs = [len(tokenize(sp.text)) for sp in spans]
    chosen: set[int] = set()
    used = 0
    for i in ranked:
        if used + costs[i] > budget and chosen:
            continue
        chosen.add(i)
        used += costs[i]
        if used >= budget:
            break
    return detokenize(context, spans, [i in chosen for i in range(len(spans))])


_FACTORIES: dict[str, Callable[[str | None], Method]] = {
    "truncation": lambda rr: make_truncation(),
    "per_token_threshold": lambda rr: make_per_token_threshold(),
    "per_token_noq": lambda rr: make_per_token_threshold(use_query=False),
    "summarization": lambda rr: make_summarization(),
    "summarization_noq": lambda rr: make_summarization_central(),
    "sieve_sentence": lambda rr: make_sieve(),
    "sieve_sentence_noq": lambda rr: make_sieve(use_query=False),
    "sieve_clause": lambda rr: make_sieve(granularity="clause"),
    "sieve_rerank": lambda rr: make_sieve(reranker_checkpoint=rr),
}

METHOD_NAMES = ["full", *_FACTORIES]


def build_method(name: str, reranker: str | None = None) -> Method:
    """Instantiate a method callable by name. ``full`` is handled specially.

    ``reranker`` points ``sieve_rerank`` at a trained sentence cross-encoder.
    """
    if name == "full":
        return full
    if name not in _FACTORIES:
        raise KeyError(f"unknown method {name!r}; known: {METHOD_NAMES}")
    return _FACTORIES[name](reranker)

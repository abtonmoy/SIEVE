"""Span-level compression: (context, query, budget) -> kept verbatim text.

The validated method. Pipeline:

  1. segment the context into sentences (coherent units — token-level deletion
     wrecks LLM readability; see docs/RESULTS.md);
  2. score each span by relevance to the query — a trained cross-encoder
     **reranker** when available, else **query-hit density** (lexical), with a
     light token-importance tiebreak;
  3. **budgeted selection** picks the best set of spans under the token budget,
     deduping near-duplicates (MMR);
  4. reconstruct verbatim: kept spans in original order (only deletion-seam
     whitespace is normalized).

Only deletes whole spans, never rewrites — so numbers, quotes and JSON inside a
kept sentence survive intact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .scorer import LexicalScorer, ScorerConfig, content_terms
from .segment import segment
from .select import LexicalRedundancy, SelectionConfig, select_budgeted
from .tokenization import detokenize
from .types import CompressionResult, ScoredToken


@dataclass
class CompressConfig:
    budget_ratio: float = 0.33              # B as a fraction of token count (the knob)
    budget_tokens: int | None = None        # absolute B; overrides budget_ratio
    use_query: bool = True
    granularity: str = "sentence"           # {"sentence", "clause"}
    reranker_checkpoint: str | None = None  # per-sentence cross-encoder span scorer
    context_reranker_checkpoint: str | None = None  # single-pass context-aware labeler
    reranker_device: str = "cuda"
    relevance_threshold: float | None = None  # if set (reranker mode): keep spans
                                              # with score > threshold, budget-free
    scorer: ScorerConfig = field(default_factory=ScorerConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)


class Compressor:
    """Public entrypoint for span-level compression."""

    def __init__(self, config: CompressConfig | None = None):
        self.config = config or CompressConfig()
        self.scorer = LexicalScorer(self.config.scorer)

    def compress(
        self, context: str, query: str | None = None, budget: int | None = None
    ) -> CompressionResult:
        cfg = self.config
        query = query if (query and cfg.use_query) else None

        scored = self.scorer.score(context, query)  # token importance (tiebreak)
        n_tokens = len(scored)
        B = budget if budget is not None else cfg.budget_tokens
        if B is None:
            B = max(1, round(n_tokens * cfg.budget_ratio))

        tokmap = [(s.token.start, s.token.end, s.keep_prob) for s in scored]
        spans = segment(context, cfg.granularity)
        qterms = content_terms(query) if query else set()

        rerank = None
        if query and cfg.context_reranker_checkpoint:
            # Single forward pass over (query, full context) — context-aware + fast.
            from .context_reranker import get_context_reranker

            rr = get_context_reranker(cfg.context_reranker_checkpoint, cfg.reranker_device)
            rerank = rr.score_spans(query, context, spans)
        elif query and cfg.reranker_checkpoint:
            from .reranker import get_reranker

            rr = get_reranker(cfg.reranker_checkpoint, cfg.reranker_device)
            rerank = rr.score_pairs(query, [sp.text for sp in spans])

        span_scored: list[ScoredToken] = []
        costs: list[int] = []
        for i, sp in enumerate(spans):
            vals = sorted((p for a, b, p in tokmap if a < sp.end and sp.start < b), reverse=True)
            ntok = len(vals)
            importance = sum(vals[: max(1, min(4, ntok))]) / max(1, min(4, ntok))
            if rerank is not None:
                value = rerank[i] + 0.1 * importance       # learned relevance dominates
            else:
                hits = len(qterms & set(re.findall(r"\w+", sp.text.lower()))) if qterms else 0
                value = importance + 0.6 * hits            # query-hit density dominates
            span_scored.append(ScoredToken(sp, keep_prob=value))
            costs.append(max(1, ntok))

        if cfg.relevance_threshold is not None and rerank is not None:
            # Budget-free: keep every span the reranker scores above the threshold
            # (the kept-ratio floats per example, hitting each doc's own sweet spot).
            # Guarantee at least the single most-relevant span.
            mask = [r > cfg.relevance_threshold for r in rerank]
            if not any(mask):
                mask[max(range(len(rerank)), key=lambda i: rerank[i])] = True
        else:
            mask = select_budgeted(
                span_scored, B, LexicalRedundancy(window=0), cfg.selection, costs=costs
            )
        kept_tokens = sum(c for c, m in zip(costs, mask) if m)
        text = detokenize(context, [s.token for s in span_scored], mask)
        return CompressionResult(
            text=text, kept_mask=mask, tokens_kept=kept_tokens,
            tokens_total=n_tokens, budget=B, meta={"granularity": cfg.granularity},
        )


def compress(context: str, query: str | None = None, budget: int | None = None, **kw) -> CompressionResult:
    """One-shot convenience wrapper around :class:`Compressor`."""
    return Compressor(CompressConfig(**kw)).compress(context, query, budget)

"""Token importance scorer — query-conditioned, pure stdlib.

Emits a per-token keep-probability used as the *importance* component when
scoring spans (see ``compress._compress_spans``). The dominant span signal is the
learned reranker or query-hit density; this provides a cheap, dependency-free
importance term and length-normalisable token weights.

Query-conditioning is proximity-based (LongLLMLingua-style): tokens near a
query-term match are boosted, so answer-bearing spans riding alongside the query
survive. There is no learned token scorer in the repo — a distilled token-level
encoder was evaluated and only matched this heuristic, so it was dropped.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .tokenization import is_word, tokenize
from .types import ScoredToken, Token

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "of", "to", "in", "on",
    "at", "by", "for", "with", "as", "is", "are", "was", "were", "be", "been",
    "being", "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "them", "his", "her", "their", "our", "your", "from",
    "so", "not", "no", "do", "does", "did", "has", "have", "had", "will",
    "would", "can", "could", "should", "may", "might", "about", "into", "over",
    "than", "too", "very", "just", "also", "there", "here", "what", "which",
    "who", "whom", "when", "where", "why", "how",
}


def content_terms(text: str) -> set[str]:
    """Lowercased non-stopword tokens — the query terms used for conditioning."""
    return {w for w in re.findall(r"\w+", text.lower()) if w not in _STOPWORDS and len(w) > 1}


@dataclass
class ScorerConfig:
    query_boost: float = 0.45  # keep-prob bump for proximity to a query-term match


class LexicalScorer:
    """Query-conditioned lexical importance over word tokens."""

    def __init__(self, config: ScorerConfig | None = None):
        self.config = config or ScorerConfig()

    def tokenize(self, context: str) -> list[Token]:
        return tokenize(context)

    def score(self, context: str, query: str | None = None) -> list[ScoredToken]:
        tokens = self.tokenize(context)
        tf = Counter(t.text.lower() for t in tokens if is_word(t))
        qterms = content_terms(query) if query else set()
        prox = self._query_proximity(tokens, qterms) if qterms else None

        scored: list[ScoredToken] = []
        for i, t in enumerate(tokens):
            w = t.text.lower()
            if not is_word(t):
                p = 0.05
            elif w in _STOPWORDS:
                p = 0.12
            else:
                p = 0.45
                if t.text[:1].isupper():
                    p += 0.15                 # proper-noun-ish
                if any(c.isdigit() for c in t.text):
                    p += 0.25                 # numbers / facts
                p += 0.18 / tf[w]             # rarer term -> more important
            if prox is not None:
                p += self.config.query_boost * prox[i]
            scored.append(ScoredToken(t, keep_prob=max(0.0, min(1.0, p))))
        return scored

    def _query_proximity(self, tokens: list[Token], qterms: set[str], tau: float = 2.5) -> list[float]:
        """Per-token exp(-distance/tau) to the nearest query-term match."""
        matches = [i for i, t in enumerate(tokens) if is_word(t) and t.text.lower() in qterms]
        if not matches:
            return [0.0] * len(tokens)
        out = []
        for i in range(len(tokens)):
            d = min(abs(i - j) for j in matches)
            w = math.exp(-d / tau)
            if d == 0:
                w *= 0.5  # damp the query echo; the model already has the question
            out.append(w)
        return out

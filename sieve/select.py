"""Budgeted selection under a token budget, with an MMR redundancy penalty.

Pick the best *set* of items (spans) whose total cost <= budget B, penalizing
redundancy between chosen items:

    maximize   sum_i x_i*value_i  -  lambda * max_{i,j chosen} redundancy_ij
    subject to sum_i x_i*cost_i  <=  B

Solved with a **lazy greedy** (CELF): the objective is monotone-submodular (value
minus an MMR penalty folded into marginal gains), so cached marginal gains are
valid upper bounds and only need re-evaluation when stale — near-linear in
practice. Deterministic for a fixed (input, budget, lambda).
"""

from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass

from .types import ScoredToken


@dataclass
class SelectionConfig:
    redundancy_lambda: float = 0.3   # weight of the MMR redundancy penalty
    use_redundancy: bool = True
    min_gain: float = 1e-9           # stop when best marginal gain <= this


def select_budgeted(
    scored: list[ScoredToken],
    budget: int,
    redundancy: "Redundancy | None" = None,
    config: SelectionConfig | None = None,
    costs: list[int] | None = None,
) -> list[bool]:
    """Return a keep-mask (per item, original order) maximizing the objective.

    ``costs`` is the per-item token count (defaults to 1 each). Total kept cost
    stays <= ``budget``.
    """
    cfg = config or SelectionConfig()
    n = len(scored)
    keep = [False] * n
    if n == 0:
        return keep

    costs = costs if costs is not None else [1] * n
    value = [s.keep_prob for s in scored]
    selected: set[int] = set()
    used = 0

    use_red = bool(redundancy) and cfg.use_redundancy
    if use_red:
        redundancy.prepare(scored)

    def marginal(i: int) -> float:
        g = value[i]
        if use_red and selected:
            g -= cfg.redundancy_lambda * redundancy.marginal_redundancy(i, selected)
        return g

    # Lazy greedy by cost-normalized marginal gain. Heap: (-priority, idx, stamp).
    heap: list[tuple[float, int, int]] = [
        (-marginal(i) / costs[i], i, 0) for i in range(n)
    ]
    heapq.heapify(heap)

    while heap and used < budget:
        neg_pri, i, stamp = heapq.heappop(heap)
        if keep[i] or costs[i] > budget - used:
            continue
        if stamp != len(selected):  # stale: re-evaluate against the current set
            heapq.heappush(heap, (-marginal(i) / costs[i], i, len(selected)))
            continue
        if -neg_pri * costs[i] <= cfg.min_gain:
            break  # gains are non-increasing; nothing left adds positive value
        keep[i] = True
        selected.add(i)
        used += costs[i]

    return keep


class Redundancy:
    """Pairwise redundancy between items. Base = none."""

    def prepare(self, scored: list[ScoredToken]) -> None:  # pragma: no cover
        pass

    def marginal_redundancy(self, candidate_idx: int, selected: set[int]) -> float:
        return 0.0


class LexicalRedundancy(Redundancy):
    """MMR redundancy = max char-n-gram cosine to any already-selected item.

    Bounded in [0,1], so the penalty suppresses near-duplicate spans without
    growing with the set size (which would otherwise gate budget usage).
    """

    def __init__(self, ngram: int = 3, window: int = 0):
        self.ngram = ngram
        self.window = window  # neighbour context for token-level use; 0 for spans
        self._vecs: list[dict[str, float]] = []

    def prepare(self, scored: list[ScoredToken]) -> None:
        import math

        texts = [s.token.text.lower() for s in scored]
        self._vecs = []
        for i in range(len(texts)):
            lo, hi = max(0, i - self.window), min(len(texts), i + self.window + 1)
            grams = _char_ngrams(" ".join(texts[lo:hi]), self.ngram)
            norm = math.sqrt(sum(v * v for v in grams.values())) or 1.0
            self._vecs.append({g: v / norm for g, v in grams.items()})

    def marginal_redundancy(self, candidate_idx: int, selected: set[int]) -> float:
        vi = self._vecs[candidate_idx]
        best = 0.0
        for j in selected:
            vj = self._vecs[j]
            small, large = (vi, vj) if len(vi) <= len(vj) else (vj, vi)
            sim = sum(w * large.get(g, 0.0) for g, w in small.items())
            best = max(best, sim)
        return best


def _char_ngrams(text: str, n: int) -> dict[str, float]:
    s = f" {text} "
    return dict(Counter(s[i : i + n] for i in range(max(0, len(s) - n + 1))))

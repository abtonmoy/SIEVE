"""Shared data structures passed between scorer -> select -> compress.

Not in the HLD's repo layout, but a single source of truth for the token model
keeps the verbatim/order guarantees (HLD §2.3) checkable in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Token:
    """A single verbatim unit with its offsets into the original string.

    Offsets are what make the verbatim guarantee auditable: the kept output is
    always a concatenation of ``original[t.start:t.end]`` slices in increasing
    order — never a rewrite.
    """

    text: str
    start: int  # char offset (inclusive) into the original context
    end: int    # char offset (exclusive)
    idx: int    # position index in the token stream

    @property
    def length(self) -> int:
        """Character length of the token's span (includes trailing whitespace)."""
        return self.end - self.start

    def text_span(self, original: str) -> str:
        """The exact original slice this token owns — the verbatim unit."""
        return original[self.start : self.end]


@dataclass
class ScoredToken:
    """A token annotated with its query-conditioned keep-probability."""

    token: Token
    keep_prob: float
    safe: bool = False  # never-drop (safe label / structural guard), HLD §2.3–2.4


@dataclass
class CompressionResult:
    """Output of the end-to-end text compressor (HLD §2)."""

    text: str                       # kept verbatim text, original order
    kept_mask: list[bool]           # per-token keep decision, len == n_tokens
    tokens_kept: int
    tokens_total: int
    budget: int                     # token budget B that was applied
    meta: dict = field(default_factory=dict)

    @property
    def ratio(self) -> float:
        """Fraction of tokens retained."""
        return self.tokens_kept / self.tokens_total if self.tokens_total else 0.0

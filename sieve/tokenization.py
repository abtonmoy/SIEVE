"""Offset-mapped tokenization shared across the pipeline.

The verbatim guarantee (HLD §2.3) rests on tokens being **contiguous, non-
overlapping spans that tile the whole string**: each token owns its word plus the
whitespace that follows it. Kept content is therefore an exact original
substring; the only normalization is a single space inserted at a *deletion seam*
(where a token was dropped between two survivors) to stop words gluing together —
the same convention LLMLingua uses. Numbers, quotes and identifiers are never
altered.

Pure stdlib — no numpy/torch needed.
"""

from __future__ import annotations

import re

from .types import Token

# Token "core" unit, in priority order:
#   1. numbers with internal separators (10,100 / 3.14 / 1889)
#   2. words including contractions & hyphenation (World's, man-made)
#   3. any other single punctuation char
_CORE = re.compile(
    r"\d[\d,.]*\d|\d"
    r"|\w+(?:['’\-]\w+)*"
    r"|[^\w\s]",
    re.UNICODE,
)


def tokenize(text: str) -> list[Token]:
    """Split ``text`` into contiguous Tokens covering the entire string.

    Token i spans ``[prev_end, next_core_start)`` so it carries its trailing
    whitespace; token 0 also carries any leading whitespace.
    """
    cores = list(_CORE.finditer(text))
    tokens: list[Token] = []
    prev_end = 0
    for i, m in enumerate(cores):
        end = cores[i + 1].start() if i + 1 < len(cores) else len(text)
        tokens.append(Token(text=m.group(), start=prev_end, end=end, idx=i))
        prev_end = end
    return tokens


def is_word(tok: Token) -> bool:
    """True if the token's core is alphanumeric (vs. punctuation)."""
    return bool(tok.text) and (tok.text[0].isalnum() or tok.text[0] == "_")


def detokenize(text: str, tokens: list[Token], mask: list[bool]) -> str:
    """Reconstruct kept text: in-order original slices, seams normalized.

    A single space is inserted between two kept tokens only when something was
    dropped between them and the raw join would merge two non-space characters.
    Every kept character is an exact slice of ``text``.
    """
    parts: list[str] = []
    prev_end: int | None = None
    for t, keep in zip(tokens, mask):
        if not keep:
            continue
        s = t.text_span(text)
        if (
            prev_end is not None
            and t.start > prev_end          # a deletion happened in the gap
            and parts
            and parts[-1][-1:].strip()      # previous char is non-space
            and s[:1].strip()               # this char is non-space
        ):
            parts.append(" ")
        parts.append(s)
        prev_end = t.end
    return "".join(parts)

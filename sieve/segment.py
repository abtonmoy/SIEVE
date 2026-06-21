"""Span segmentation — coherent units for span-level SIEVE.

The token-level benchmark showed that deleting scattered tokens wrecks LLM
readability; keeping whole, coherent spans wins. This module splits text into
**sentences** or finer **clauses**, with the same offset-tiling contract as the
tokenizer: spans are contiguous and cover the whole string, so keeping any subset
reconstructs exactly-verbatim text (seams normalized).

Pure stdlib.
"""

from __future__ import annotations

import re

from .types import Token

_PATTERNS = {
    # A sentence: a run without sentence-ending punctuation, plus its terminator.
    "sentence": re.compile(r"[^.!?\n]+[.!?]*", re.UNICODE),
    # A clause: also break on ; : , and dashes for finer (still coherent) units.
    "clause": re.compile(r"[^.!?;:,\n]+[.!?;:,]*", re.UNICODE),
}


def segment(text: str, mode: str = "sentence") -> list[Token]:
    """Split ``text`` into contiguous spans (as Tokens) covering the whole string.

    ``Token.text`` is the visible (stripped) span used for scoring/redundancy;
    ``[start, end)`` tiles the original (each span carries its trailing whitespace),
    so reconstruction is verbatim.
    """
    pattern = _PATTERNS.get(mode)
    if pattern is None:
        raise ValueError(f"unknown segmentation mode {mode!r}; use 'sentence' or 'clause'")
    cores = [m for m in pattern.finditer(text) if m.group().strip()]
    spans: list[Token] = []
    prev_end = 0
    for i, m in enumerate(cores):
        end = cores[i + 1].start() if i + 1 < len(cores) else len(text)
        spans.append(Token(text=m.group().strip(), start=prev_end, end=end, idx=i))
        prev_end = end
    return spans

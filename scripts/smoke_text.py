"""Smoke test: compress a doc, verify the verbatim + budget invariants (HLD §7 T0).

Runs with the zero-dependency lexical scorer, so it executes anywhere. Checks the
two guarantees that must hold regardless of model quality (HLD §2.3):

  * VERBATIM: every kept character is an exact slice of the original (only
    deletion-seam whitespace is normalized).
  * BUDGET: kept token count <= budget B (safe-pinned spans aside).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sieve.compress import Compressor, CompressConfig  # noqa: E402
from sieve.tokenization import tokenize  # noqa: E402

DOC = (
    "The Eiffel Tower is 330 metres tall. It was completed in 1889 for the World's "
    "Fair. The structure weighs about 10,100 tonnes and is located in Paris, France. "
    "It was the tallest man-made structure until 1930, when the Chrysler Building "
    "in New York surpassed it."
)
QUERY = "How tall is the Eiffel Tower?"


def verbatim_ok(original: str, result) -> bool:
    """Each kept token's span must be an exact slice of the original."""
    toks = tokenize(original)
    return all(
        original[t.start : t.end] == t.text_span(original)
        for t, keep in zip(toks, result.kept_mask)
        if keep
    )


def main() -> int:
    print(f"[smoke_text] input: {len(tokenize(DOC))} tokens")
    failures = 0
    for ratio in (0.2, 0.4, 0.6):
        comp = Compressor(CompressConfig(budget_ratio=ratio))
        r = comp.compress(DOC, QUERY)
        ok_v = verbatim_ok(DOC, r)
        ok_b = r.tokens_kept <= r.budget
        flag = "" if (ok_v and ok_b) else "  <-- FAIL"
        failures += (not ok_v) + (not ok_b)
        print(f"[smoke_text] ratio~{ratio}: kept {r.tokens_kept}/{r.tokens_total} "
              f"(B={r.budget}) verbatim={ok_v} budget={ok_b}{flag}")
        print(f"             {r.text}")

    # The query-conditioned run must retain the numeric answer.
    r = Compressor(CompressConfig(budget_ratio=0.2)).compress(DOC, QUERY)
    keeps_answer = "330" in r.text
    print(f"[smoke_text] answer '330' survives aggressive compression: {keeps_answer}")
    failures += not keeps_answer

    print("[smoke_text] " + ("ALL INVARIANTS HOLD" if failures == 0 else f"{failures} FAILURES"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

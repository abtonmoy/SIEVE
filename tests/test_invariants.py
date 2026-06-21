"""Core unit tests — everything runnable without ML deps (no torch/transformers).

Covers the verbatim/budget guarantees, the budgeted-selection algorithm (incl. the
MMR redundancy dedup), sentence segmentation, the query-conditioned lexical scorer,
and end-to-end span compression with the lexical scorer.
"""

from __future__ import annotations

from sieve.compress import Compressor, CompressConfig
from sieve.scorer import LexicalScorer, ScorerConfig
from sieve.segment import segment
from sieve.select import LexicalRedundancy, SelectionConfig, select_budgeted
from sieve.tokenization import detokenize, tokenize
from sieve.types import ScoredToken


# --------------------------------------------------------------------------- #
# Tokenization (the verbatim contract)
# --------------------------------------------------------------------------- #

def test_tokenize_tiles_the_string_exactly():
    text = "  Hello, world's 10,100 man-made test.  "
    assert "".join(t.text_span(text) for t in tokenize(text)) == text


def test_tokenize_keeps_numbers_and_contractions_whole():
    cores = [t.text for t in tokenize("World's 10,100 man-made")]
    assert "World's" in cores and "10,100" in cores and "man-made" in cores


def test_detokenize_inserts_seam_space_only_at_deletions():
    text = "alpha beta gamma delta"
    toks = tokenize(text)
    assert detokenize(text, toks, [True, False, True, False]).split() == ["alpha", "gamma"]
    text2 = "a.b"  # the real seam case: dropping punctuation with no trailing space
    assert detokenize(text2, tokenize(text2), [True, False, True]) == "a b"


# --------------------------------------------------------------------------- #
# Budgeted selection
# --------------------------------------------------------------------------- #

def _toks(words):
    return tokenize(" ".join(words))


def test_budgeted_respects_budget():
    toks = _toks([f"w{i}" for i in range(10)])
    scored = [ScoredToken(t, 0.5 + 0.01 * i) for i, t in enumerate(toks)]
    assert sum(select_budgeted(scored, budget=4, config=SelectionConfig(use_redundancy=False))) <= 4


def test_budgeted_prefers_high_value():
    toks = _toks([f"w{i}" for i in range(5)])
    scored = [ScoredToken(toks[i], v) for i, v in enumerate([0.1, 0.9, 0.2, 0.8, 0.3])]
    mask = select_budgeted(scored, budget=2, config=SelectionConfig(use_redundancy=False))
    assert mask == [False, True, False, True, False]


def test_redundancy_dedups_near_duplicates():
    # Two identical high-value items + one unique; budget=2. Redundancy should not
    # spend both slots on the duplicates.
    toks = tokenize("cat cat dog")
    scored = [ScoredToken(toks[0], 0.9), ScoredToken(toks[1], 0.9), ScoredToken(toks[2], 0.7)]
    plain = select_budgeted(scored, 2, config=SelectionConfig(use_redundancy=False))
    deduped = select_budgeted(scored, 2, LexicalRedundancy(window=0), SelectionConfig(redundancy_lambda=1.0))
    assert plain == [True, True, False]
    assert deduped[2] is True and sum(deduped) <= 2


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #

def test_segment_tiles_the_string_and_is_verbatim():
    text = "First sentence. Second one! A third?  "
    spans = segment(text, "sentence")
    assert "".join(s.text_span(text) for s in spans) == text
    assert len(spans) == 3


# --------------------------------------------------------------------------- #
# Lexical scorer
# --------------------------------------------------------------------------- #

def test_lexical_scorer_boosts_query_neighbours():
    ctx = "The capital of France is Paris and it is lovely."
    by_word = {s.token.text.lower(): s.keep_prob
               for s in LexicalScorer(ScorerConfig()).score(ctx, "What is the capital of France?")}
    assert by_word["paris"] > by_word["lovely"]


# --------------------------------------------------------------------------- #
# End-to-end span compression (lexical scorer, no API/torch)
# --------------------------------------------------------------------------- #

def test_compress_is_verbatim_and_within_budget():
    ctx = ("The Eiffel Tower is 330 metres tall. It was completed in 1889. "
           "Bananas are rich in potassium. The structure is in Paris, France.")
    out = Compressor(CompressConfig()).compress(ctx, "How tall is the tower?", budget=12)
    assert out.tokens_kept <= out.budget
    # output is a concatenation of original slices (verbatim, minus seam spaces)
    for w in out.text.split():
        assert w in ctx


def test_compress_keeps_query_relevant_sentence():
    ctx = ("Bananas are rich in potassium. The Eiffel Tower is 330 metres tall. "
           "Chess is a board game for two players.")
    out = Compressor(CompressConfig()).compress(ctx, "How tall is the Eiffel Tower?", budget=10)
    assert "330" in out.text


def test_query_off_changes_selection():
    ctx = ("Bob likes apples. Carol studies chlorophyll in plant cells. Dave plays chess.")
    q = "What does Carol study?"
    on = Compressor(CompressConfig(use_query=True)).compress(ctx, q, budget=8).text
    off = Compressor(CompressConfig(use_query=False)).compress(ctx, q, budget=8).text
    assert on != off

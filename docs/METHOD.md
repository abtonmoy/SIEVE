# Method

SIEVE compresses a context to a token budget by selecting whole, query-relevant
sentences and dropping the rest. The output is a **verbatim** subsequence of the
input. Pipeline (`sieve/compress.py::Compressor.compress`):

```
context, query, budget
        │
        ▼
1. segment ──► sentences (or clauses), tiling the string with char offsets
        │
        ▼
2. score each span (best available):
     context_reranker(query, FULL doc)  one pass, context-aware   [best]
     reranker(query, span)              per-sentence cross-encoder
     query-hit density + importance     lexical, zero-dependency
        │
        ▼
3. select:  threshold (keep score > τ, budget-free)   [best]
     or     budgeted set-selection (lazy greedy ≤ budget), MMR dedup
        │
        ▼
4. reconstruct: kept spans, original order, verbatim (seams normalized)
```

## 1. Segmentation (`sieve/segment.py`)

`segment(text, "sentence"|"clause")` splits the text into spans that **tile the
string**: each span carries its trailing whitespace, so concatenating any subset
of spans in order reproduces exactly-verbatim text. Sentences split on `.!?`;
clauses additionally split on `;:,` and dashes (finer, less coherent — sentences
won in practice).

A span is a `Token` (`sieve/types.py`): `text` is the visible string (for
scoring), `[start, end)` is the slice it owns (for reconstruction).

## 2. Span scoring

Three interchangeable scorers produce a per-span value; pick by latency/accuracy
and what's installed. Precedence in `compress.py`: context-reranker → cross-encoder
→ lexical.

**Context-aware reranker (`sieve/context_reranker.py`, the best).** A long-context
token-classifier (ModernBERT-base, 8k ctx) reads `(query, FULL document)` in **one
forward pass** and predicts a keep-probability per token; a span's score is the mean
keep-prob over its tokens. Conditioning each sentence on the *whole* document beats
scoring sentences independently (EXIT/Provence; our F1 0.50 vs 0.37). Trained
supervised on HotpotQA gold supporting facts at the document level (§ Training).
Cost: one ~150M-param pass per document (~94 ms/doc on a 4060).

**Cross-encoder reranker (`sieve/reranker.py`, lighter).** ELECTRA-small over
`(query, sentence)` pairs, returning a relevance probability per sentence (N passes
per document). Faster per pass but blind to the rest of the document. Span value =
`reranker_score + 0.1 · importance` (lexical tiebreak).

**Lexical (`sieve/scorer.py`, zero-dependency fallback).** Each span's value is
**query-hit density** (count of query content-terms it contains) plus a top-k mean
of its token keep-probs. Token keep-prob blends content-word/rarity signals with a
**proximity boost**: tokens near a query-term match are up-weighted
(LongLLMLingua-style), so the answer span riding alongside the query survives.
With no query, only the importance term remains (query-agnostic mode).

Why query-hit *density* and not a length-averaged mean: averaging a few relevant
tokens over a 20-token sentence drowns the signal. Density (and top-k) keep it
sharp. This single change moved the lexical method from "loses to summarization" to
"competitive" (see RESULTS.md §4).

## 3. Selection (`sieve/select.py`, `sieve/compress.py`)

Two modes:

**Adaptive threshold (best, budget-free).** Set `relevance_threshold = τ`: keep
every span whose reranker score exceeds τ (guaranteeing at least the top-1). The
kept-ratio floats per document — each prompt keeps roughly its own supporting set,
hitting its own denoising sweet spot. Robust across a wide compression range with
no budget to tune (EXIT/Provence use the same idea; τ generalizes across domains).

**Budgeted set-selection.** `select_budgeted` maximizes, over the chosen set `S`:

```
Σ_{i∈S} value_i  −  λ · max_{i,j∈S} redundancy_ij      s.t.  Σ_{i∈S} cost_i ≤ B
```

- `cost_i` = the span's token count; `B` = the budget in tokens.
- Redundancy is **MMR**: the *max* char-n-gram cosine similarity to any
  already-selected span, bounded in `[0,1]`. Using `max` (not a sum over the set)
  is essential — a growing sum would overwhelm the values and stop selection far
  below budget. MMR only suppresses near-duplicate spans.
- Solved with **lazy greedy (CELF)**: marginal gains are non-increasing, so cached
  gains are valid upper bounds and are re-evaluated only when stale. Near-linear,
  deterministic for fixed `(input, budget, λ)`.

## 4. Reconstruction (`sieve/tokenization.py::detokenize`)

Kept spans are concatenated as exact slices of the original string, in order. A
single space is inserted only at a *deletion seam* where two kept spans would
otherwise glue together. Every kept character is verbatim; numbers, quotes, and
JSON inside a kept sentence are untouched. This is the same convention LLMLingua
uses.

## Training

Both scorers train on HotpotQA gold supporting facts (**train** split only;
benchmarked on **validation** → no leakage). Each loads once via a cached
`get_*` accessor.

**Context-aware labeler (`sieve/context_reranker.py`, the best).**
```bash
python -m sieve.context_reranker --limit 5000 --epochs 2 --batch-size 16 --device cuda
# >=24 GB GPU; on 8 GB use --batch-size 4 --max-length 1536 (grad checkpointing is on)
```
- **Data** (`eval/data.py::hotpot_documents`): per example, the full context plus
  the char ranges of the gold supporting sentences. Tokens inside a supporting
  sentence are positive; document-level per-token BCE.
- **Model**: ModernBERT-base (8k context) as a 1-logit token classifier, gradient
  checkpointing on (so it fits modest VRAM). `scripts/train_context_pod.sh` does
  install + train + a free generalization check in one shot.
- **Cost**: 5000 docs, 2 epochs, ~40 min on an L4 (loss ≈ 0.69 → 0.05).
- **Result**: F1 0.50 at ~13% tokens; held-out recall@1 0.85 (SQuAD) / 0.74 (CoQA).

**Cross-encoder (`sieve/reranker.py`, lighter alternative).**
```bash
python -m sieve.reranker --limit 5000 --neg-ratio 3 --epochs 2 --device cuda
```
- **Data** (`eval/data.py::hotpot_sentence_pairs`): `(query, sentence, label)`
  triples, negatives subsampled to `neg_ratio` per positive.
- **Model**: ELECTRA-small 1-logit sequence classifier; per-pair BCE.
- **Cost**: ~48k pairs, 2 epochs, ~3 min on an RTX 4060 (loss ≈ 0.40 → 0.31).
- **Result**: relevant sentence ≈ 0.85, distractors ≈ 0.05; F1 0.37.

## Verbatim & budget guarantees (tested)

`tests/test_invariants.py` (no torch/API) checks: token/segment offset-tiling
reproduces the input exactly; `detokenize` never glues words; `select_budgeted`
respects the budget, prefers high value, and dedups near-duplicates; compression
output is a verbatim subset within budget and keeps the query-relevant sentence.

## Using it

```python
from sieve.compress import Compressor, CompressConfig

# Best: context-aware scorer + adaptive threshold (budget-free).
comp = Compressor(CompressConfig(
    granularity="sentence",
    context_reranker_checkpoint="checkpoints/context_reranker",
    reranker_device="cuda",
    relevance_threshold=0.1,          # keep sentences scoring above τ
))
result = comp.compress(context, query)        # no budget needed in threshold mode
# result.text, result.tokens_kept, result.tokens_total, result.kept_mask

# Alternatives:
#   reranker_checkpoint="checkpoints/reranker"  -> lighter per-sentence cross-encoder
#   omit both checkpoints                       -> zero-dependency lexical scorer
#   budget=300 (no threshold)                   -> fixed token budget instead of τ
```

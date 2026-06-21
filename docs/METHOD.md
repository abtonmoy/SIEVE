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
2. score each span:
     reranker(query, span)          if a reranker checkpoint is given
     query-hit density + importance otherwise (lexical)
        │
        ▼
3. budgeted set-selection (lazy greedy) under Σ tokens ≤ budget, MMR dedup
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

Two interchangeable scorers produce a per-span value:

**Reranker (`sieve/reranker.py`, the winning configuration).** A cross-encoder
(`AutoModelForSequenceClassification`, ELECTRA-small) takes `(query, sentence)` and
returns a relevance probability. It is trained supervised on HotpotQA gold
supporting-fact labels (§ Training). Span value = `reranker_score + 0.1 ·
importance` (the lexical term is a light tiebreak).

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

## 3. Budgeted selection (`sieve/select.py`)

`select_budgeted` maximizes, over the chosen set `S`:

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

## Training the reranker (`sieve/reranker.py`)

```bash
python -m sieve.reranker --limit 5000 --neg-ratio 3 --epochs 2 --device cuda
```

- **Data** (`eval/data.py::hotpot_sentence_pairs`): mine `(query, sentence, label)`
  triples from the HotpotQA **train** split — `label = 1` if the sentence is a gold
  supporting fact, else 0. Negatives subsampled to `neg_ratio` per positive.
  Trained on `train`, benchmarked on `validation` → **no leakage**.
- **Model**: ELECTRA-small as a 1-logit sequence classifier; per-pair BCE.
- **Cost**: ~48k pairs, 2 epochs, ~3 min on an RTX 4060. Loss ≈ 0.40 → 0.31.
- **Result**: scores a relevant sentence ≈ 0.85, distractors ≈ 0.05. Loaded once
  via a cached `get_reranker(checkpoint, device)`.

## Verbatim & budget guarantees (tested)

`tests/test_invariants.py` (no torch/API) checks: token/segment offset-tiling
reproduces the input exactly; `detokenize` never glues words; `select_budgeted`
respects the budget, prefers high value, and dedups near-duplicates; compression
output is a verbatim subset within budget and keeps the query-relevant sentence.

## Using it

```python
from sieve.compress import Compressor, CompressConfig

comp = Compressor(CompressConfig(
    granularity="sentence",
    reranker_checkpoint="checkpoints/reranker",  # omit for the lexical scorer
    reranker_device="cuda",
))
result = comp.compress(context, query, budget=300)   # budget in tokens
# result.text, result.tokens_kept, result.tokens_total, result.kept_mask
```

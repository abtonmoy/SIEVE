# Results

All numbers are from the eval harness against a **frozen Claude Haiku**
(`claude-haiku-4-5-20251001`) target — compress the context, feed it to Claude with
the question, score the answer (EM/F1) vs. gold. Answers are cached
(`results/answer_cache.json`), so reruns are free. Scorer/reranker ran on an
RTX 4060. Data: SQuAD (short, single-paragraph) and HotpotQA-distractor (long,
multi-hop, ~1k-token contexts with 8 distractor paragraphs).

> Absolute F1 is deflated because Claude answers more verbosely than SQuAD/HotpotQA
> exact-span gold; the **relative** ordering across methods is what matters.

## TL;DR

| | short context (SQuAD) | long, multi-hop (HotpotQA) |
|---|---|---|
| best method | `truncation` | **`sieve_context`** (F1 0.50 @ 13% tokens) |
| token-level deletion | loses | loses (and can't compress) |
| query-conditioning | marginal | **~2× lift** |
| compression vs. full context | below ceiling | **above ceiling** (denoising) |
| vs. Bear-2 (The Token Company) | — | query-agnostic: Bear-2 wins; query-aware: SIEVE wins |

## Headline: HotpotQA, mean F1 (best operating point; kept-ratio in parens)

![Quality vs. tokens kept](img/pareto.png)

| method | best F1 | at ratio | |
|---|---|---|---|
| **sieve_context** (context-aware, single-pass) | **0.50** | 0.13 | the winner |
| sieve_rerank (per-sentence cross-encoder) | 0.37 | 0.19–0.33 | |
| sieve_adaptive (cross-encoder, threshold) | ~0.34 | flat 0.09–0.42 | robust, no knob |
| full (all tokens) | 0.31 | 1.0 | the ceiling it beats |
| **bear2** (The Token Company) | 0.25 | 0.68 | query-agnostic |
| summarization (query-overlap) | 0.24 | 0.50 | |
| truncation | 0.16 | 0.50 | |

The best compressor keeps **~13% of tokens and scores F1 0.50 — vs 0.31 for the
full context** (+61%), 0.37 for the per-sentence cross-encoder (+35%), and 0.21–0.25
for Bear-2 (~2×). Aggressively dropping everything but the supporting sentences
*denoises* the prompt; the better the sentence selector, the larger the gain.
(`per_token_threshold` is stuck at ratio ~0.5 — on long Wikipedia text half the
tokens look individually important, so token-level deletion can't even compress
aggressively.)

### Context-aware single-pass scorer — the decisive upgrade

The deep-research review's top recommendation (EXIT/Provence): score sentences
**conditioned on the whole document in one forward pass**, not independently. We
trained a **ModernBERT-base token-labeler** (8k context, ~150M params) on HotpotQA
gold supporting facts, aggregating per-token keep-probs to sentences
(`sieve/context_reranker.py`); trained on a RunPod L4 (~40 min, grad checkpointing).

- **Accuracy:** F1 0.50 vs the per-sentence cross-encoder's 0.37 (+35%).
- **Generalization (answer-sentence recall@1 on datasets it never trained on):**
  SQuAD **0.846** (vs cross-encoder 0.73, lexical 0.67) and CoQA **0.735** (vs
  lexical 0.62) — transfers across two different distributions, not HotpotQA-specific.
- **Latency tradeoff (honest):** one pass of ModernBERT-base is ~94 ms p50, *slower*
  than the tiny ELECTRA cross-encoder's 57 ms — the 10× larger model offsets the
  single-pass saving. We bought accuracy, not speed; a distilled/smaller long-context
  encoder would recover the latency.

## Query-conditioning is the decisive lever (HotpotQA)

![Query-conditioned vs. agnostic](img/query.png)

| | B=0.1 | B=0.2 | B=0.35 | B=0.5 |
|---|---|---|---|---|
| sieve_sentence (query-aware) | 0.16 | 0.18 | 0.26 | 0.28 |
| sieve_sentence_noq (query-blind) | 0.07 | 0.09 | 0.11 | 0.21 |

Blind to the question, sentence selection is no better than truncation; with it,
~2× at every budget. This is exactly where query-conditioning should matter —
long context where the relevant facts are buried among distractors.

## Head-to-head vs. Bear-2 (The Token Company)

Bear-2 (`bear-2`) via the live API (`POST /v1/compress`). It is **query-agnostic**
and **aggressiveness-driven** (no token budget), so we swept aggressiveness
∈ {0.2,0.4,0.6,0.8,0.9}, recorded the *actual* kept-ratio, and scored through the
same Claude harness. The pareto plot above includes it (`bear2`, the blue line).

Mean F1 at matched compression (≈35% of tokens kept):

| method | F1 @ ratio≈0.35 | uses the query? |
|---|---|---|
| sieve_rerank (ours, trained) | **0.37** | yes |
| sieve_sentence (ours, lexical) | 0.26 | yes |
| summarization | 0.23 | yes |
| **bear2** | **0.21** | no |
| per_token_threshold | ~0.14 | token-level |
| truncation | 0.13 | no |
| sieve_sentence_noq (ours) | 0.11 | no |

Two opposite, both-true conclusions:

- **Query-agnostic (Bear-2's mode — the fair comparison): Bear-2 wins.** Among
  methods that don't see the question, Bear-2 (0.21) beats our query-blind SIEVE
  (0.11), truncation (0.13), and token-level deletion (~0.14) at the same ratio.
  It's a strong, fast, general-purpose compressor; on its own turf it is better
  than our query-agnostic compression.
- **Query-aware (RAG/agent setting): SIEVE wins.** `sieve_rerank` (0.37) beats
  Bear-2 (0.21) by ~75% at the same ratio, and even a trivial query-overlap
  summarizer (0.23) edges it. Bear-2's best score (0.25 at ratio 0.68) stays
  *below* the full context, because — being query-blind — it keeps distractor
  paragraphs; `sieve_rerank` exceeds full context by denoising.

One-liner: **Bear-2 wins when nobody sees the query; SIEVE wins when the query is
available — query-conditioning is the lever, and Bear-2 doesn't pull it.**

## Latency

End-to-end **compression** latency (excludes the LLM answer call), HotpotQA
contexts (~1.2k tokens), SIEVE on an RTX 4060:

| method | mean | p50 | p95 |
|---|---|---|---|
| sieve_rerank (cross-encoder over every sentence) | 57 ms | 48 ms | 119 ms |
| sieve_sentence (lexical, no model) | 21 ms | 17 ms | 49 ms |
| Bear-2 (API, reported) | ~6 ms @10k tok; bar <120 ms @200k | — | — |

SIEVE's reranker is real-time but **heavier than Bear-2's token classifier and
needs a GPU**; Bear-2 is a hosted API with a lighter model. This is a real
tradeoff in Bear-2's favour on cost/latency/deployability.

## How we got here (four benchmarks)

**1. SQuAD, token-level (the original design).** Token-deletion methods
(`per_token`, LLMLingua-style self-information, token-level SIEVE) all scored
~0.12–0.46 and lost to `summarization` (0.54–0.61) and even `truncation`
(0.21–0.60). Deleting scattered tokens shreds grammar; the LLM reads coherent
spans far better. → **Switch the unit of deletion from tokens to sentences.**

**2. SQuAD, query-agnostic (Bear-2's regime).** With nobody seeing the question,
coherent-span methods still beat token-deletion at aggressive budgets — but
`truncation` (keep the first N tokens) is unbeatable on short single-paragraph
context. → **SQuAD is the wrong arena; there's nothing for selection to do.**

**3. HotpotQA, span-level.** On long multi-hop context, `truncation` collapses
(0.07–0.16, worst) — it chops off gold paragraphs scattered through the document.
Span-SIEVE with a query-hit-density scorer beats truncation ~2–3× and reaches/edges
`summarization`. (The initial mean-pooled span score diluted the query signal and
lost; switching to query-hit density fixed it.) → **The regime that needs
compression; query-aware span selection wins.**

**4. HotpotQA, trained reranker.** Replacing the lexical span scorer with a
cross-encoder trained on gold supporting-fact labels produced the headline result
above — compression that beats the full context. → **The right training pays off.**

### What did *not* work
- **Token-level deletion**: lost in every benchmark; can't compress long text
  (individually-important tokens everywhere).
- **A distilled token-level encoder scorer** (ELECTRA-small, with long-context
  windowing): only *matched* the zero-dependency lexical scorer for span selection
  — query-hit density does the heavy lifting, so a learned *token* importance adds
  nothing. The win required a learned *span* scorer (the reranker), not a token one.
- **Stage-2 RL against Claude** (sampling token masks, rewarding answer quality):
  trains the losing token-level primitive and puts the LLM in the loop (slow,
  costly). Supervising a sentence reranker on dataset gold labels is strictly
  better here — cheaper, stronger signal, no API in the loop.

## Reproduce

```bash
uv pip install -e ".[api,ml,plots]"        # ANTHROPIC_API_KEY in .env
python -m sieve.reranker --limit 5000 --epochs 2 --device cuda
bash scripts/benchmark.sh hotpotqa 100 8

# Bear-2 head-to-head (needs TTC_API_KEY in .env):
python scripts/bench_bear2.py --task hotpotqa --limit 100 \
    --aggressiveness 0.2 0.4 0.6 0.8 0.9 --out results/bear2_hotpot.csv
# then merge bear2_hotpot.csv with the SIEVE CSV and re-plot
```

Raw CSVs are under `results/` (`bench_hotpot_rerank.csv`, `bench_hotpot_final.csv`,
`bench_squad.csv`, …); `bench_hotpot_canonical.csv` is the merged set behind the
two plots above.

## Honest boundaries

- The scorers are **supervised on HotpotQA gold labels** — effectively a learned
  query→sentence retriever. Cross-domain generalization is **tested** (held-out SQuAD
  recall@1 0.85, CoQA 0.74), but still within QA; non-QA domains are untested.
- Findings are on Claude Haiku at `--limit 100`, single seed; absolute F1 is
  verbosity-deflated — the **relative** method ranking is the apples-to-apples signal.
- Latency: the context-aware ModernBERT scorer is ~94 ms/doc — accurate but heavier
  than Bear-2's hosted classifier; distillation would recover it.
- The "compression beats full" (denoising) effect is specific to long,
  distractor-heavy inputs; on clean short context, full context is the ceiling.

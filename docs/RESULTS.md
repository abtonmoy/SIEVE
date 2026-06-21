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
| best method | `truncation` | **`sieve_rerank`** |
| token-level deletion | loses | loses (and can't compress) |
| query-conditioning | marginal | **~2× lift** |
| compression vs. full context | below ceiling | **above ceiling** (denoising) |

## Headline: HotpotQA, mean F1 (kept-ratio in parens)

![Quality vs. tokens kept](../results/plot_pareto.png)

| method | B=0.1 | B=0.2 | B=0.35 | B=0.5 |
|---|---|---|---|---|
| full (all tokens) | 0.31 | 0.31 | 0.31 | 0.31 |
| **sieve_rerank** (trained span scorer) | 0.29(.09) | **0.37**(.19) | **0.37**(.33) | 0.29(.47) |
| sieve_sentence (lexical span scorer) | 0.16(.09) | 0.18(.19) | 0.26(.33) | 0.28(.48) |
| summarization (query-overlap) | 0.19(.10) | 0.19(.20) | 0.23(.35) | 0.24(.50) |
| per_token_threshold (token deletion) | 0.11(.47) | 0.12(.47) | 0.14(.51) | 0.18(.57) |
| truncation | 0.07(.10) | 0.10(.20) | 0.13(.35) | 0.16(.50) |

`sieve_rerank` at ~20–33% of tokens **scores higher than the full context** (0.37
vs 0.31): dropping distractor paragraphs *denoises* the prompt so Claude answers
the multi-hop question more accurately. It beats lexical span-SIEVE and the
summarizer by ~2× and truncation by ~4×. Note `per_token_threshold` is stuck at
ratio ~0.5 — on long Wikipedia text, half the tokens look individually important,
so token-level deletion can't even hit aggressive budgets.

## Query-conditioning is the decisive lever (HotpotQA)

![Query-conditioned vs. agnostic](../results/plot_query.png)

| | B=0.1 | B=0.2 | B=0.35 | B=0.5 |
|---|---|---|---|---|
| sieve_sentence (query-aware) | 0.16 | 0.18 | 0.26 | 0.28 |
| sieve_sentence_noq (query-blind) | 0.07 | 0.09 | 0.11 | 0.21 |

Blind to the question, sentence selection is no better than truncation; with it,
~2× at every budget. This is exactly where query-conditioning should matter —
long context where the relevant facts are buried among distractors.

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
```

Raw CSVs are under `results/` (`bench_hotpot_rerank.csv`, `bench_hotpot_final.csv`,
`bench_squad.csv`, …); `bench_hotpot_canonical.csv` is the merged set behind the
two plots above.

## Honest boundaries

- The reranker is **supervised on HotpotQA gold labels** — effectively a learned
  sentence retriever for that distribution. Cross-domain generalization is untested.
- Findings are on Claude Haiku at `--limit 100`; absolute F1 is verbosity-deflated.
- The "compression beats full" (denoising) effect is specific to long,
  distractor-heavy inputs; on clean short context, full context is the ceiling.

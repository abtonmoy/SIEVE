# SIEVE — query-conditioned span compression for long-context prompts

SIEVE compresses a long context for an LLM by **selecting the query-relevant
sentences** and dropping the rest — verbatim, no rewriting. A trained model scores
each sentence against the query; a budgeted (or threshold-based) set-selection
keeps the best ones with a redundancy penalty.

On long, multi-hop, distractor-filled context (HotpotQA), compressing to **~13% of
tokens beats feeding the full context** to Claude (**F1 0.50 vs 0.31, +61%**) —
dropping distractor paragraphs *denoises* the prompt. The best scorer is a
**context-aware, single-pass sentence labeler**. See [docs/RESULTS.md](docs/RESULTS.md).

```python
from sieve.compress import compress

r = compress(long_context, query="...",
             context_reranker_checkpoint="checkpoints/context_reranker",  # the best scorer
             relevance_threshold=0.1)                                     # budget-free
print(r.text, r.tokens_kept, "/", r.tokens_total)   # verbatim subset of the input
```

## What we learned (live Claude benchmarks, frozen `claude-haiku-4-5`)

This started as a token-level deletion method (per [HLD](docs/original-design.md));
the benchmarks overturned that design and drove a series of upgrades:

1. **Deleting individual tokens is the wrong primitive** — it shreds grammar; the
   LLM answers worse. It loses in every regime.
2. **Select coherent spans (sentences).** On short context (SQuAD) nothing beats
   truncation; the value appears on **long, multi-hop** context.
3. **Query-conditioning is the decisive lever** (~2× on HotpotQA).
4. **Train the span scorer on gold supporting-fact labels** → it beats the
   full-context ceiling (denoising). A per-sentence cross-encoder hits F1 0.37.
5. **Adaptive threshold > fixed budget** — keep sentences above a relevance τ;
   robust across a 4.6× compression range with no budget knob.
6. **Context-aware single-pass scoring is the decisive upgrade** (research-backed:
   EXIT/Provence). A ModernBERT labeler that reads the whole document at once hits
   **F1 0.50 at 13% tokens** (+35% over the cross-encoder), and generalizes to
   held-out **SQuAD (recall@1 0.85)** and **CoQA (0.74)**.
7. **vs. Bear-2 (The Token Company), head-to-head on Claude:** in its query-agnostic
   mode Bear-2 beats our query-agnostic compression; with the query available
   (RAG/agents), SIEVE beats Bear-2 ~2×. Bear-2 is faster and needs no GPU — a real
   tradeoff.

Full tables and the four-benchmark journey: [docs/RESULTS.md](docs/RESULTS.md).
Method internals: [docs/METHOD.md](docs/METHOD.md).

## Results (live Claude `claude-haiku-4-5`, HotpotQA, mean F1)

Compress the context, feed it to a frozen Claude, score the answer vs. gold. Best
operating point per method (kept-ratio in parens):

| method | best F1 | tokens kept | vs. full |
|---|---|---|---|
| **sieve_context** — context-aware, single-pass *(ours)* | **0.50** | 13% | **+61%** |
| sieve_rerank — per-sentence cross-encoder *(ours)* | 0.37 | 19–33% | +19% |
| sieve_adaptive — cross-encoder + threshold *(ours)* | ~0.34 | 9–42% | +10% |
| full context (the ceiling it beats) | 0.31 | 100% | — |
| **Bear-2** (The Token Company) | 0.25 | 68% | −19% |
| summarization (query-overlap) | 0.24 | 50% | −23% |
| truncation | 0.16 | 50% | −48% |

![Quality vs. tokens kept](docs/img/pareto.png)

**`sieve_context` keeps ~13% of tokens and beats the full prompt by 61%** — dropping
distractor paragraphs denoises the input. It tops the per-sentence cross-encoder by
35% and Bear-2 by ~2×.

**Query-conditioning is the decisive lever** (query-aware vs. query-blind, ~2×):

![Query-conditioned vs. agnostic](docs/img/query.png)

**Head-to-head vs. Bear-2:** in its query-agnostic mode Bear-2 beats *our*
query-agnostic compression; once the query is available (RAG/agents), SIEVE beats
Bear-2 ~2× at matched ratio — query-conditioning is the lever Bear-2 doesn't pull.

**Generalization (held-out, answer-sentence recall@1):** SQuAD **0.85**, CoQA
**0.74** — both beat the lexical baseline; it transfers, not HotpotQA-memorized.

## Install (uv)

```bash
uv venv
uv pip install -e .            # core: stdlib only (segment/select/compress + offline eval)
uv pip install -e ".[api,ml]"  # Claude target + reranker training + datasets (CUDA torch)
uv pip install -e ".[plots]"   # PNG plots
```

Put your key in `.env` (gitignored): `ANTHROPIC_API_KEY=...` (aliases like
`ANTHROPIC-API` are accepted; `TTC_API_KEY` enables the Bear-2 comparison).

## Reproduce the headline result

```bash
# 1. Train the context-aware sentence labeler on HotpotQA gold supporting facts.
#    Needs a >=24 GB GPU (ModernBERT). On RunPod, after uploading the repo:
bash scripts/train_context_pod.sh           # train + auto generalization check
#    (or on an 8 GB card: it fits with the grad-checkpointing config, just slower)

# 2. Benchmark vs. Claude across thresholds (answers cached -> reruns free)
python scripts/bench_adaptive.py --task hotpotqa --limit 100 \
    --context-reranker checkpoints/context_reranker --thresholds 0.1 0.2 0.3 0.5 \
    --device cuda --workers 8 --out results/context_hotpot.csv
python -m eval.plots results/context_hotpot.csv
```

Other entry points:
```bash
# Lighter alternative scorer (no long-context GPU): per-sentence cross-encoder
python -m sieve.reranker --limit 5000 --epochs 2 --device cuda     # ~3 min on a 4060
bash scripts/benchmark.sh hotpotqa 100 8                           # full method sweep

# Bear-2 head-to-head (needs TTC_API_KEY)
python scripts/bench_bear2.py --task hotpotqa --limit 100 --aggressiveness 0.2 0.4 0.6 0.8 0.9

# Free generalization check (no API): answer-sentence recall on a held-out set
python scripts/check_generalization.py --context-reranker checkpoints/context_reranker --task squad

# No-API smoke (stdlib only)
python scripts/smoke_text.py
python -m eval.harness --task toy --summarize
```

## Layout

```
sieve/                   # the library (pure stdlib except the trained scorers)
  segment.py             # split context into sentences/clauses (verbatim tiling)
  scorer.py              # query-conditioned lexical token importance (no deps)
  reranker.py            # per-sentence cross-encoder (ELECTRA)        [torch]
  context_reranker.py    # single-pass context-aware labeler (ModernBERT) — the best
  select.py              # budgeted set-selection + MMR redundancy
  compress.py            # pipeline: segment -> score -> select -> reconstruct
  tokenization.py        # offset-mapped tokens; verbatim detokenize
  types.py               # Token / ScoredToken / CompressionResult
eval/
  data.py                # toy split + SQuAD/HotpotQA/CoQA loaders + training miners
  answerer.py            # Claude/OpenAI targets (cached) + offline extractive proxy
  bear2.py               # Bear-2 (The Token Company) API wrapper
  metrics.py             # EM / F1 / answer-recall
  baselines.py           # truncation, summarization, per-token, sieve variants
  harness.py             # sweep -> CSV (+ summary table)
  plots.py               # quality / query / latency plots
  env.py                 # .env loader (alias-aware)
scripts/
  train_context_pod.sh   # one-shot: train context model + generalization check (GPU)
  bench_adaptive.py      # threshold sweep (per-sentence or context reranker) -> CSV
  bench_bear2.py         # Bear-2 vs SIEVE head-to-head
  check_generalization.py# free answer-sentence recall on a held-out dataset
  benchmark.sh           # full method sweep vs Claude
  smoke_text.py          # verbatim + budget invariants (no API)
docs/                    # METHOD.md, RESULTS.md, original-design.md
tests/                   # offline unit tests (no torch/API)
```

## Scope & honest boundaries

- SIEVE's value is specific to **long-context RAG/agent** prompts. On short inputs,
  use truncation — there's nothing for selection to do.
- The scorers are **supervised on HotpotQA gold supporting-fact labels**, but
  generalization is **tested**, not assumed: held-out SQuAD recall@1 0.85, CoQA 0.74.
- **Latency tradeoff:** the context-aware ModernBERT scorer is ~94 ms/doc (one pass,
  GPU) — more accurate but heavier than the tiny cross-encoder (57 ms) or Bear-2's
  hosted classifier. We bought accuracy, not speed; distillation would recover it.
- Compression is **verbatim**: the output is a concatenation of original sentence
  slices in order (only deletion-seam whitespace is normalized).
- Benchmarks are 100 examples, one model (Haiku), single seed; F1 is absolute-
  deflated by Claude's verbosity vs. exact-span gold. The **relative** method
  comparison is apples-to-apples real-LLM.

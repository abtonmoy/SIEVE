# SIEVE — query-conditioned span compression for long-context prompts

SIEVE compresses a long context for an LLM by **selecting the query-relevant
sentences** under a token budget and dropping the rest — verbatim, no rewriting.
A small trained **cross-encoder reranker** scores each sentence against the query;
a budgeted set-selection keeps the best ones with a redundancy penalty.

On long, multi-hop, distractor-filled context (HotpotQA), compressing to ~20% of
tokens **beats feeding the full context** to Claude (F1 0.37 vs 0.31) — dropping
distractor paragraphs denoises the prompt. See [docs/RESULTS.md](docs/RESULTS.md).

```python
from sieve.compress import compress

r = compress(long_context, query="...", budget=300,
             reranker_checkpoint="checkpoints/reranker")
print(r.text, r.tokens_kept, "/", r.tokens_total)   # verbatim subset of the input
```

## What we learned (the short version)

This started as a token-level deletion method (per HLD; now
[docs/original-design.md](docs/original-design.md)). Four live Claude benchmarks
overturned that design:

1. **Deleting individual tokens is the wrong primitive** — it shreds grammar and
   the LLM answers worse. It loses in every regime.
2. **Select coherent spans (sentences) instead.** On short context (SQuAD)
   nothing beats truncation; the value appears on **long, multi-hop** context.
3. **Query-conditioning is the decisive lever** (~2× on HotpotQA).
4. **A reranker trained on gold supporting-fact labels** is what pushes
   compression *past the full-context ceiling*.

Full evidence, tables, and plots: [docs/RESULTS.md](docs/RESULTS.md).
Method internals: [docs/METHOD.md](docs/METHOD.md).

## Install (uv)

```bash
uv venv
uv pip install -e .            # core: stdlib only
uv pip install -e ".[api,ml]"  # Claude target + reranker training + datasets (CUDA torch)
uv pip install -e ".[plots]"   # PNG plots
```

Put your key in `.env` (gitignored): `ANTHROPIC_API_KEY=...`

## Reproduce the headline result

```bash
# 1. Train the sentence reranker on HotpotQA gold supporting facts (~3 min on a 4060)
uv run python -m sieve.reranker --limit 5000 --epochs 2 --device cuda

# 2. Benchmark vs. baselines on a frozen Claude target (answers cached -> reruns free)
bash scripts/benchmark.sh hotpotqa 100 8
#    -> results/bench_hotpotqa.csv + results/plot_*.png
```

No-API smoke (stdlib only): `python scripts/smoke_text.py` and
`python -m eval.harness --task toy --summarize`.

## Layout

```
sieve/                 # the library (pure stdlib except reranker.py)
  segment.py           # split context into sentences/clauses (verbatim tiling)
  scorer.py            # query-conditioned lexical token importance
  reranker.py          # trained (query, sentence) cross-encoder  [needs torch]
  select.py            # budgeted set-selection + MMR redundancy
  compress.py          # the pipeline: segment -> score -> select -> reconstruct
  tokenization.py      # offset-mapped tokens; verbatim detokenize
  types.py             # Token / ScoredToken / CompressionResult
eval/
  data.py              # toy split + SQuAD/HotpotQA loaders + reranker pair miner
  answerer.py          # Claude/OpenAI targets (cached) + offline extractive proxy
  metrics.py           # EM / F1 / answer-recall
  baselines.py         # truncation, summarization, per-token, sieve variants
  harness.py           # sweep -> CSV
  plots.py             # quality/query/latency plots
  env.py               # .env loader
docs/                  # METHOD.md, RESULTS.md, original-design.md
scripts/               # smoke_text.py, benchmark.sh
tests/                 # offline unit tests (no torch/API)
```

## Scope & honest boundaries

- SIEVE's value is specific to **long-context RAG/agent** prompts. On short inputs,
  use truncation.
- The reranker is **supervised on HotpotQA gold labels** — it is effectively a
  learned sentence retriever for that data distribution; cross-domain
  generalization is untested.
- The compression is **verbatim**: the output is a concatenation of original
  sentence slices in order (only deletion-seam whitespace is normalized).

> **Historical — original design hypothesis (superseded).** This is the initial
> high-level design, centered on *token-level* deletion plus a multimodal
> extension. Live benchmarks disproved the token-level premise; the validated
> method is *sentence-level* selection with a trained reranker. See
> [RESULTS.md](RESULTS.md) and [METHOD.md](METHOD.md). Kept for provenance.

---

# HLD — Query-Conditioned Budget-Constrained Context Compression

**Codename:** SIEVE — *Selective Information Extraction via Verbatim Editing*
**Challenge:** The Token Company Compression Challenge
**Core claim:** Beat per-token deletion classifiers by selecting the optimal **set** of tokens under a budget, **conditioned on the query** — keeping every property the judges care about (deterministic, cache-safe, verbatim, closed-API compatible) — then show the same importance principle generalizes to **images** where deletion structurally cannot go.

---

## 0. Why this wins *this* audience (read first)

The judges (The Token Company) ship **Bear-2**: a small ML classifier that scores each token and **deletes** the least important ones. Their public, load-bearing design commitments:

- **Delete only** — never summarize/paraphrase/generate → deterministic, cache-safe, verbatim (citations/numbers/JSON survive).
- **Fast** — <50ms typical, p95 150ms, 100k tokens <100ms.
- **Closed-API compatible** — works as middleware in front of GPT/Claude/Gemini.
- **Mostly query-agnostic** — compresses an input without knowing the question.
- **Admitted gaps** — "not designed for code / structured languages"; text-only.

To impress them, an entry must **respect those constraints** (so it's legible as a real competitor, not a toy that ignores their reality) and then **out-think a per-token classifier on its own axis**. The two structural weaknesses of independent per-token scoring:

1. **Independence** — token importance is *joint*; dropping token A changes whether B is redundant. A per-token model can't see that cleanly.
2. **Query-blindness** — for RAG/agents (their stated ICP) the query is available, and question-aware selection (LongLLMLingua) beats question-agnostic by a lot.

**SIEVE attacks both** while staying deletion-only, deterministic, and verbatim. Multimodal is the **range demonstration** layered on top — deletion can't apply to image patches, so we use a soft-token bridge there and *say so explicitly*: "this is the frontier deletion can't reach."

---

## 1. System overview

```
                          ┌────────────────────────── SIEVE ──────────────────────────┐
                          │                                                            │
  raw context ──────────▶ │  ┌──────────────┐   token       ┌─────────────────────┐   │
  (+ optional query)      │  │ Importance   │   keep-probs   │ Budgeted Selection  │   │ ──▶ compressed
                          │  │ Scorer       │ ─────────────▶ │ (set-level, under   │   │     context
                          │  │ (encoder,    │   + pairwise   │  token budget B)    │   │     (verbatim,
                          │  │  query-cond) │   redundancy   │                     │   │      reordered=NO)
                          │  └──────────────┘                └─────────────────────┘   │
                          │         ▲                                                  │
                          │         │ safe-label mask (never-drop spans)               │
                          └─────────┼──────────────────────────────────────────────────┘
                                    │
              TEXT PATH ────────────┘                          downstream
                                                               frozen LLM
              IMAGE PATH ─────────────────────────────────▶  (GPT/Claude/Gemini  ──▶ answer
                ┌──────────────┐   region      ┌───────────┐    or open VLM)
   image ─────▶ │ Vision       │  importance   │ Soft-Token│
                │ Importance + │ ────────────▶ │ Bridge    │ ──▶ k vectors (open-VLM only)
                │ Encoder      │               │ (trainable)│
                └──────────────┘               └───────────┘
```

Two paths, one principle (**importance estimation**):

- **Text path (the core, on their turf):** importance scoring → **budgeted set selection** → verbatim deletion. Deterministic, cache-safe, closed-API compatible.
- **Image path (the differentiator, past their turf):** region importance → soft-token bridge → k vectors for an open VLM. Honestly framed as "deletion can't tokenize an image; here's how the same idea extends."

---

## 2. Text core — the part that beats them

### 2.1 Importance Scorer
A small **bidirectional encoder** (DeBERTa-v3-small / ELECTRA-small, ~40–140M) doing **token sequence labeling**, not independent scoring.

- **Input:** `[QUERY] <q> [SEP] [CONTEXT] <tokens...>` — query prepended so every context token's score is **query-conditioned** via cross-attention through the encoder stack. (Query optional; if absent, falls back to query-agnostic — still works.)
- **Output per token:** keep-probability `p_i ∈ [0,1]`.
- **Why bidirectional encoder:** full left+right context per token captures joint structure a causal/independent scorer misses. This is the architectural lever over a vanilla per-token classifier.

### 2.2 Budgeted Selection (the headline novelty)
Independent thresholding (`keep if p_i > τ`) is what a per-token classifier does. SIEVE instead solves **"pick the best *set* of tokens whose total length ≤ budget B"**, accounting for **redundancy** between kept tokens.

Objective (maximize retained information under budget):
```
maximize   Σ_i x_i · value_i  −  λ · Σ_{i,j} x_i x_j · redundancy_ij
subject to Σ_i x_i · len_i  ≤  B
           x_i ∈ {0,1},  x_i = 1 for all safe-label tokens
```
- `value_i` = query-conditioned keep-prob from §2.1.
- `redundancy_ij` = similarity between token/span embeddings (penalize keeping two spans that say the same thing — directly fixes the independence weakness).
- Solved greedily (submodular-style lazy greedy) for speed → stays within the latency budget; exact ILP only for ablation.

**This is the slide:** a per-token classifier *cannot* express "these two are individually important but redundant together." SIEVE can. That's the architectural win, in one sentence.

### 2.3 Constraint preservation (matching their guarantees)
- **Verbatim + original order:** we only ever **drop**; never reorder, never rewrite → citations, numbers, JSON values intact; identical to their core promise.
- **Determinism:** greedy selection is deterministic for a given (input, budget, λ) → **prompt caches stay valid**; changing budget = new cache key (same model as theirs).
- **Safe labels:** spans the user marks (IDs, exact quotes, code identifiers) get `x_i = 1` hard-pinned — feature parity with their "safe labels."
- **Aggressiveness knob:** budget B *is* the aggressiveness parameter; low B = aggressive, high B = light.

### 2.4 Structure-aware mode (fills their admitted gap)
They say Bear-2 is "not designed for code/JSON." SIEVE adds a **syntactic guard**: a lightweight parse (tree-sitter / JSON tokenizer) marks structural tokens (braces, keys, delimiters, code identifiers) as **never-drop**, so deletion happens only in droppable regions (prose, comments, whitespace-equivalent filler). Output stays parseable. Optional, on by a `structured=true` flag. Directly addresses a limitation they've named publicly.

### 2.5 Training the scorer (the deep part)
The hard question under all deletion methods: **what is ground-truth "droppable"?** Two-stage:

**Stage 1 — distillation (cheap, gets us working).**
Teacher signal = token importance from a strong LLM. Two label sources, ensembled:
- LLMLingua-2-style: teacher LLM perplexity / a teacher's token-attribution → soft keep labels.
- Self-information from a frozen reference LM.
Train the encoder as token classifier on these labels (BCE per token). This alone reproduces a competitive baseline.

**Stage 2 — downstream-feedback finetuning (the wow).**
Optimize for the thing that actually matters: **does the answer survive deletion?**
- Sample a deletion under current policy → run frozen target LLM on (compressed context, query) → score answer vs. gold.
- Reward = task score − μ·(tokens kept). Update scorer toward deletions that preserve (or improve) answers at lower token count.
- Implement as a simple REINFORCE / preference signal over keep-masks (no decoder grads needed — target LLM is a black box, fits closed-API reality).
- Even a *small* demonstrated lift from Stage 2 is a strong research story: "we trained against true downstream preservation, not a proxy."

---

## 3. Image path — the differentiator (past their turf)

Honest framing: **deletion can't tokenize an image into droppable verbatim units, and the determinism/cache/verbatim story doesn't apply to vision.** So here the *same importance principle* takes a different mechanism.

- **Vision encoder (frozen):** SigLIP / CLIP image tower → patch features.
- **Region importance:** score patches by query-conditioned relevance (reuse the importance idea — which regions matter for the query).
- **Soft-Token Bridge (trainable):** a small Perceiver/Q-Former resampler maps the most-important regions into **k vectors** in an **open VLM's** input-embedding space (Qwen2-VL class). Thousands of patch tokens → k vectors.
- **Scope honesty in the writeup:** open-weights VLM only (needs `inputs_embeds`); not deterministic-verbatim like the text core. This is *extension*, not a replacement for their product — and saying so is what makes it credible rather than naive.

The unifying line for judges: **"Importance estimation is the spine. For text, importance drives verbatim deletion — on your exact constraints, but set-level and query-aware. For images, deletion can't apply, so the same importance drives a soft-token bridge. One idea, two mechanisms, matched to what each modality allows."**

---

## 4. Evaluation (build this FIRST — it's what convinces them)

### 4.1 Baselines (must beat / match)
| Baseline | Why it's here |
|---|---|
| Full context (uncompressed) | quality ceiling, token-cost worst case |
| Random/truncation deletion at budget B | dumb floor |
| **Per-token threshold (our scorer, independent)** | **ablation isolating the budgeted-selection win** |
| LLMLingua-2 | the strong public deletion baseline |
| Summarization at budget B | shows why delete-only wins on verbatim tasks |
| (If accessible) Bear-2 API at matched ratio | direct, gutsy, head-to-head |

### 4.2 Tasks & metrics
| Track | Dataset (small split) | Metric | Point being made |
|---|---|---|---|
| Text QA | SQuAD / HotpotQA / **CoQA** (they cite CoQA) | EM / F1 | core quality-vs-tokens |
| Long-context QA | LongBench subset | F1 | query-conditioning shines |
| Exact-retrieval | needle-in-haystack, exact-quote | recall | verbatim guarantee holds |
| Structured | JSON/code-understanding QA | accuracy + **parse-valid %** | fills their admitted gap |
| Image QA | DocVQA / VQAv2 subset | accuracy | differentiator generalizes |

### 4.3 The three money plots
1. **Quality vs. tokens-kept** — SIEVE Pareto-dominates per-token-threshold *and* LLMLingua-2. The gap between SIEVE and our-own-per-token-ablation **is the architectural contribution, isolated.**
2. **Query-conditioned vs. query-agnostic** — same model, query on/off; show the lift on QA/LongBench.
3. **End-to-end latency vs. input size** — confirm we stay in real-time territory (their bar: <100ms @100k). Count scorer + selection honestly.

> Reproduce their headline as a credibility flex: they report CoQA 93.3→95.3 at −8.2% tokens. Land a comparable or better point on the same task and the room believes everything else.

---

## 5. Latency budget (must stay real-time to be legible)
```
total = encode/score (encoder fwd) + select (greedy) ≪ their 100ms@100k bar?
```
- Encoder fwd on ~100k tokens is the cost driver → chunk + batch; use a small encoder (ELECTRA-small).
- Greedy submodular selection is near-linear with lazy evaluation → cheap.
- Target: same order of magnitude as Bear-2 (<~150ms p95). If we're slower, say so and show the quality/latency tradeoff; don't hide it.

---

## 6. Repo layout
```
sieve/
├── HLD.md
├── README.md                  # quickstart + the 3 plots
├── src/
│   ├── scorer.py              # query-conditioned token encoder (DeBERTa/ELECTRA-small)
│   ├── select.py              # budgeted submodular selection + redundancy
│   ├── safe_labels.py         # never-drop spans
│   ├── structure.py           # tree-sitter / JSON guard (structured mode)
│   ├── compress.py            # end-to-end text API: (context, query, budget) -> kept text
│   ├── train_distill.py       # Stage 1
│   ├── train_feedback.py      # Stage 2 (REINFORCE over keep-masks)
│   └── image/
│       ├── vision.py          # frozen SigLIP + region importance
│       └── bridge.py          # Perceiver resampler -> k vectors (open VLM)
├── eval/
│   ├── harness.py             # all baselines + SIEVE -> CSV
│   ├── baselines.py           # truncation, per-token-threshold, LLMLingua-2, summarization
│   └── plots.py               # the 3 figures
└── scripts/
    ├── smoke_text.py          # compress a doc, verify verbatim + budget honored
    ├── smoke_image.py         # open-VLM inputs_embeds check
    └── run_all.sh
```

---

## 7. Build order (hackathon, risk-tiered)
| Phase | Deliverable | Gate (don't proceed without) |
|---|---|---|
| **T0** | Eval harness runs full-context + truncation baselines on CoQA/SQuAD | numbers reproduce sanely |
| **T1** | Distilled scorer + **independent-threshold** deletion; beats truncation | a working verbatim compressor |
| **T2 ★** | **Budgeted set-selection + query-conditioning**; beats the T1 per-token ablation | the Pareto gap appears — *this is the win* |
| **T3** | Structure-aware mode (parse-valid % on JSON/code) | fills their stated gap |
| **T4** | Stage-2 downstream-feedback finetune; show any lift | research depth |
| **T5 ★** | Image path: region importance → bridge → DocVQA number | differentiator on the board |
| **T6** | Latency plot, README, the 3 money plots, head-to-head vs Bear-2 if API access | demo-ready |

★ = the two slides that win. If time collapses: **T0–T2 alone is a complete, credible, on-their-turf entry.** T5 is the differentiator. Everything else is depth.

---

## 8. The 90-second pitch
1. "You delete tokens with a per-token classifier. That's locally greedy and query-blind."
2. "We delete too — same determinism, same cache-safety, same verbatim guarantee — but we pick the optimal **set** under a budget, conditioned on the query, penalizing redundancy. Here's the Pareto gap over per-token scoring." *(plot 1 + 2)*
3. "We also close your stated code/JSON gap with a structure guard — parse-valid output." *(parse-valid %)*
4. "We trained against true downstream answer preservation, not a proxy label." *(Stage-2 lift)*
5. "And because importance generalizes, the same idea extends to images where deletion can't — here it is on DocVQA." *(differentiator)*
6. "Text on your turf, beating per-token scoring on your own constraints. Images past your turf. One idea: importance estimation."

---

## 9. Honest risk register
- **Stage-2 feedback training may not converge in time** → it's T4, not on the critical path; T2 carries the entry.
- **Budgeted selection latency** on 100k tokens → mitigate with chunked scoring + lazy greedy; worst case, present the quality win and the latency tradeoff openly.
- **Image path needs open-VLM `inputs_embeds`** → smoke-test day 0 (scripts/smoke_image.py); if it fails, multimodal degrades to "region-importance crop selection" (still a deletion analogy for images) rather than a bridge.
- **Bear-2 head-to-head** depends on API access → nice-to-have, not required; our own per-token ablation is the honest internal baseline regardless.
- **Don't over-claim multimodal** → frame as extension beyond deletion's reach, never as beating their core product on their constraints (it can't — it's not deterministic/verbatim).

---

## 10. Prior art to cite
- **LLMLingua / LongLLMLingua / LLMLingua-2** — perplexity & distilled-classifier token deletion; query-aware compression (the lineage SIEVE extends).
- **Selective-Context** — self-information token pruning.
- **The Token Company / Bear-2** — deletion-only middleware; the constraints SIEVE respects and the baseline it targets.
- **Submodular selection** — set-level coverage under budget with redundancy penalty (the selection layer).
- **xRAG / ICAE / In-Context Former** — soft-token compression (the image-path bridge).
- **Perceiver / Q-Former** — learnable resampler (image bridge module).

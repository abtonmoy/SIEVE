"""Context-aware sentence labeler — single forward pass over (query, full context).

The cross-encoder reranker (``reranker.py``) scores each (query, sentence) pair
independently and blind to the rest of the document, in N forward passes. The
literature (EXIT, Provence) shows conditioning each sentence's relevance on the
*whole* document beats independent scoring, and folding it into one pass makes
pruning effectively free. This module does that:

  * a long-context token-classification encoder (ModernBERT, 8k ctx) reads
    (query, full context) ONCE and predicts a keep-probability per token;
  * per-sentence score = mean keep-prob over the sentence's tokens.

Trained supervised on HotpotQA gold supporting facts at the document level
(``eval.data.hotpot_documents``): tokens inside a gold supporting sentence are
positive. Requires the ``[ml]`` extra.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from .types import Token


@dataclass
class ContextRerankerConfig:
    encoder: str = "answerdotai/ModernBERT-base"   # 8192-token context, fast
    max_length: int = 2048
    epochs: int = 2
    batch_size: int = 8
    lr: float = 2e-5
    device: str = "cuda"
    seed: int = 0
    out_dir: str = "checkpoints/context_reranker"


class ContextReranker:
    """Single-pass (query, context) -> per-sentence keep-probability."""

    def __init__(self, checkpoint: str, device: str = "cuda", max_length: int = 2048):
        self.checkpoint = checkpoint
        self.device = device
        self.max_length = max_length
        self._model = None
        self._tok = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self._tok = AutoTokenizer.from_pretrained(self.checkpoint)
        self._model = (
            AutoModelForTokenClassification.from_pretrained(self.checkpoint, num_labels=1)
            .to(self.device).eval()
        )

    def score_spans(self, query: str, context: str, spans: list[Token]) -> list[float]:
        """One forward pass; return a keep-prob per span (mean over its tokens)."""
        import torch

        if self._model is None:
            self.load()
        enc = self._tok(
            query, context, return_offsets_mapping=True, truncation="only_second",
            max_length=self.max_length, return_tensors="pt",
        )
        seq_ids = enc.sequence_ids(0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            probs = torch.sigmoid(self._model(**enc).logits[0, :, 0]).tolist()

        sub = [(offsets[i][0], offsets[i][1], probs[i])
               for i in range(len(probs)) if seq_ids[i] == 1 and offsets[i][0] != offsets[i][1]]
        out = []
        for sp in spans:
            vals = [p for a, b, p in sub if a < sp.end and sp.start < b]
            out.append(sum(vals) / len(vals) if vals else 0.0)
        return out


@lru_cache(maxsize=4)
def get_context_reranker(checkpoint: str, device: str = "cuda") -> ContextReranker:
    rr = ContextReranker(checkpoint, device)
    rr.load()
    return rr


# --------------------------------------------------------------------------- #
# Training (token labels from gold supporting-sentence char ranges)
# --------------------------------------------------------------------------- #

def _features(documents, tok, config):
    feats = []
    for d in documents:
        enc = tok(d["query"], d["context"], return_offsets_mapping=True,
                  truncation="only_second", max_length=config.max_length)
        seq_ids = enc.sequence_ids(0)
        offsets = enc["offset_mapping"]
        ranges = d["support_ranges"]
        labels = []
        for i, (a, b) in enumerate(offsets):
            if seq_ids[i] != 1 or a == b:
                labels.append(-100.0)
            else:
                labels.append(1.0 if any(a < e and s < b for s, e in ranges) else 0.0)
        feats.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels})
    return feats


def _collate(batch, pad_id, device):
    import torch

    m = max(len(f["input_ids"]) for f in batch)
    ids, attn, labs = [], [], []
    for f in batch:
        pad = m - len(f["input_ids"])
        ids.append(f["input_ids"] + [pad_id] * pad)
        attn.append(f["attention_mask"] + [0] * pad)
        labs.append(f["labels"] + [-100.0] * pad)
    return (torch.tensor(ids, device=device), torch.tensor(attn, device=device),
            torch.tensor(labs, dtype=torch.float, device=device))


def train(documents, config: ContextRerankerConfig | None = None) -> str:
    import random

    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    config = config or ContextRerankerConfig()
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        print("[ctx-reranker] CUDA unavailable -> CPU")
        config.device = "cpu"
    torch.manual_seed(config.seed)
    random.seed(config.seed)

    tok = AutoTokenizer.from_pretrained(config.encoder)
    model = AutoModelForTokenClassification.from_pretrained(config.encoder, num_labels=1)
    try:  # big activation-memory saver for long sequences (ModernBERT global attn)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception as e:
        print(f"[ctx-reranker] gradient checkpointing unavailable: {e}")
    model.to(config.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)
    pad_id = tok.pad_token_id or 0

    feats = _features(list(documents), tok, config)
    npos = sum(1 for f in feats for x in f["labels"] if x == 1.0)
    print(f"[ctx-reranker] {len(feats)} docs, {npos} positive tokens | {config.encoder} | {config.device}", flush=True)

    steps_per_epoch = (len(feats) + config.batch_size - 1) // config.batch_size
    for epoch in range(config.epochs):
        random.shuffle(feats)
        running, nb = 0.0, 0
        for si, start in enumerate(range(0, len(feats), config.batch_size)):
            ids, attn, labs = _collate(feats[start:start + config.batch_size], pad_id, config.device)
            logits = model(input_ids=ids, attention_mask=attn).logits[..., 0]
            mask = labs != -100.0
            if mask.sum() == 0:
                continue
            loss = binary_cross_entropy_with_logits(logits[mask], labs[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1
            if si % 25 == 0:
                print(f"[ctx-reranker] epoch {epoch+1}/{config.epochs} step {si}/{steps_per_epoch} "
                      f"loss={running/max(1,nb):.4f}", flush=True)
        print(f"[ctx-reranker] epoch {epoch+1}/{config.epochs} done loss={running/max(1,nb):.4f}", flush=True)

    os.makedirs(config.out_dir, exist_ok=True)
    model.save_pretrained(config.out_dir)
    tok.save_pretrained(config.out_dir)
    print(f"[ctx-reranker] saved -> {config.out_dir}")
    return config.out_dir


def main() -> None:
    import argparse

    from eval.data import hotpot_documents

    p = argparse.ArgumentParser(description="Train the context-aware sentence labeler")
    p.add_argument("--limit", type=int, default=2000, help="HotpotQA TRAIN documents")
    p.add_argument("--encoder", default=ContextRerankerConfig.encoder)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=ContextRerankerConfig.max_length)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="checkpoints/context_reranker")
    args = p.parse_args()

    docs = hotpot_documents("train", args.limit)
    cfg = ContextRerankerConfig(encoder=args.encoder, epochs=args.epochs,
                                batch_size=args.batch_size, max_length=args.max_length,
                                device=args.device, out_dir=args.out)
    train(docs, cfg)


if __name__ == "__main__":
    main()

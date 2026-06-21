"""Query-conditioned sentence reranker — a learned span scorer (HLD §2.5, evolved).

The benchmarks showed span-level SIEVE wins, but its sentence scorer was a lexical
query-hit heuristic. This trains a small cross-encoder to score (query, sentence)
relevance directly — supervised on HotpotQA's **gold supporting-fact labels**
(which sentences actually support the answer). No LLM in the loop: strong, cheap,
and exactly the signal span selection needs.

Inference: ``score_pairs(query, sentences) -> [relevance in (0,1)]``.
Requires the ``[ml]`` extra (torch + transformers).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache


@dataclass
class RerankerConfig:
    encoder: str = "google/electra-small-discriminator"
    epochs: int = 2
    batch_size: int = 64
    lr: float = 3e-5
    max_length: int = 160       # query + one sentence is short
    device: str = "cuda"
    seed: int = 0
    out_dir: str = "checkpoints/reranker"


class SentenceReranker:
    """Cross-encoder: (query, sentence) -> relevance score in (0,1)."""

    def __init__(self, checkpoint: str, device: str = "cuda", max_length: int = 160):
        self.checkpoint = checkpoint
        self.device = device
        self.max_length = max_length
        self._model = None
        self._tok = None

    def load(self) -> None:
        import torch  # noqa: F401
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = self.device
        if dev.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                dev = "cpu"
        self.device = dev
        self._tok = AutoTokenizer.from_pretrained(self.checkpoint)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(self.checkpoint, num_labels=1)
            .to(dev).eval()
        )

    def score_pairs(self, query: str, sentences: list[str], batch_size: int = 128) -> list[float]:
        import torch

        if self._model is None:
            self.load()
        out: list[float] = []
        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i : i + batch_size]
            enc = self._tok(
                [query] * len(chunk), chunk,
                padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits[:, 0]
            out.extend(torch.sigmoid(logits).tolist())
        return out


@lru_cache(maxsize=4)
def get_reranker(checkpoint: str, device: str = "cuda") -> SentenceReranker:
    """Cached loader so the model is read once across many Compressor instances."""
    rr = SentenceReranker(checkpoint, device)
    rr.load()
    return rr


# --------------------------------------------------------------------------- #
# Training (supervised on gold supporting-fact labels)
# --------------------------------------------------------------------------- #

def train(pairs: list[tuple[str, str, int]], config: RerankerConfig | None = None) -> str:
    """Fine-tune the cross-encoder on (query, sentence, label) pairs; return ckpt."""
    import random

    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    config = config or RerankerConfig()
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        print("[reranker] CUDA unavailable -> CPU")
        config.device = "cpu"
    torch.manual_seed(config.seed)
    random.seed(config.seed)

    tok = AutoTokenizer.from_pretrained(config.encoder)
    model = AutoModelForSequenceClassification.from_pretrained(config.encoder, num_labels=1)
    model.to(config.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr)

    pairs = list(pairs)
    pos = sum(1 for _, _, y in pairs if y)
    print(f"[reranker] {len(pairs)} pairs ({pos} positive) | encoder={config.encoder} | device={config.device}")

    for epoch in range(config.epochs):
        random.shuffle(pairs)
        running, nb = 0.0, 0
        for start in range(0, len(pairs), config.batch_size):
            batch = pairs[start : start + config.batch_size]
            q = [p[0] for p in batch]
            s = [p[1] for p in batch]
            y = torch.tensor([float(p[2]) for p in batch], device=config.device)
            enc = tok(q, s, padding=True, truncation=True, max_length=config.max_length,
                      return_tensors="pt").to(config.device)
            logits = model(**enc).logits[:, 0]
            loss = binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1
        print(f"[reranker] epoch {epoch+1}/{config.epochs} loss={running/max(1,nb):.4f}")

    os.makedirs(config.out_dir, exist_ok=True)
    model.save_pretrained(config.out_dir)
    tok.save_pretrained(config.out_dir)
    print(f"[reranker] saved -> {config.out_dir}")
    return config.out_dir


def main() -> None:
    import argparse

    from eval.data import hotpot_sentence_pairs

    p = argparse.ArgumentParser(description="Train the query-conditioned sentence reranker")
    p.add_argument("--limit", type=int, default=3000, help="HotpotQA TRAIN examples to mine pairs from")
    p.add_argument("--neg-ratio", type=int, default=3)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="checkpoints/reranker")
    args = p.parse_args()

    pairs = hotpot_sentence_pairs(split="train", limit_examples=args.limit, neg_ratio=args.neg_ratio)
    cfg = RerankerConfig(epochs=args.epochs, batch_size=args.batch_size, device=args.device, out_dir=args.out)
    train(pairs, cfg)


if __name__ == "__main__":
    main()

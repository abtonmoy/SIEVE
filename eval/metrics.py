"""Task metrics — SQuAD-style EM/F1 plus answer-recall (HLD §4.2).

Pure stdlib. ``answer_recall`` is the cleanest signal of the verbatim-survival
claim: the fraction of gold-answer tokens still present anywhere in the compressed
context. If compression deletes the needle, recall drops — directly measuring the
thing SIEVE promises to protect.
"""

from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize(text: str) -> str:
    """SQuAD normalization: lowercase, strip punctuation/articles, collapse ws."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize(prediction) == normalize(gold))


def f1(prediction: str, gold: str) -> float:
    pred_toks = normalize(prediction).split()
    gold_toks = normalize(gold).split()
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def answer_recall(context: str, gold: str) -> float:
    """Fraction of gold-answer tokens present in ``context`` (survival signal)."""
    gold_toks = normalize(gold).split()
    if not gold_toks:
        return 1.0
    ctx = set(normalize(context).split())
    return sum(1 for t in gold_toks if t in ctx) / len(gold_toks)


def best_over_golds(fn, prediction: str, golds: list[str]) -> float:
    """Max metric over a list of acceptable gold answers (SQuAD multi-answer)."""
    return max((fn(prediction, g) for g in golds), default=0.0)


# Task -> primary metric name, for the harness/plots.
PRIMARY_METRIC = {
    "coqa": "f1",
    "squad": "f1",
    "hotpotqa": "f1",
    "longbench": "f1",
    "needle": "answer_recall",
    "json_qa": "exact_match",
    "docvqa": "exact_match",
}

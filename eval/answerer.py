"""Target answerer — consumes (compressed context, query) -> answer (HLD §4).

The harness scores the answerer's output to measure whether compression preserved
what's needed. Backends:

  * ``ExtractiveAnswerer`` — zero-dep: returns the best-matching span in the
    (compressed) context. Makes "did the answer survive compression?" measurable
    offline with no API/model. The default.
  * ``OpenAIAnswerer`` / ``AnthropicAnswerer`` — closed-API targets (the real ICP;
    HLD §0). Gated on API keys.
  * ``HFAnswerer`` — a local instruct model via transformers. Gated.

All share ``answer(context, query) -> str``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Protocol

from .env import load_dotenv


class Answerer(Protocol):
    def answer(self, context: str, query: str) -> str: ...


_SENT = re.compile(r"[^.!?\n]+[.!?]?")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "at",
    "for", "and", "or", "what", "which", "who", "how", "when", "where", "why",
    "did", "does", "do", "was", "with", "by", "it", "its", "that", "this",
}


def _terms(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"\w+", text) if w.lower() not in _STOP and len(w) > 1}


class ExtractiveAnswerer:
    """Pick the context sentence most relevant to the query (zero deps).

    Relevance = query-term overlap, lightly rewarding numeric tokens (answers are
    often numbers/entities). Returns the whole best sentence as the prediction;
    F1 against gold then measures whether the answer span survived compression.
    """

    def answer(self, context: str, query: str) -> str:
        qterms = _terms(query)
        best, best_score = "", -1.0
        for m in _SENT.finditer(context):
            sent = m.group().strip()
            if not sent:
                continue
            words = _terms(sent)
            overlap = len(qterms & words)
            has_num = any(c.isdigit() for c in sent)
            score = overlap + 0.5 * has_num
            if score > best_score:
                best, best_score = sent, score
        return best


class OpenAIAnswerer:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self._client = None

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def answer(self, context: str, query: str) -> str:
        self._ensure()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Answer the question using only the context. Be concise."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()


class AnthropicAnswerer:
    """Anthropic Claude target (the closed-API ICP, HLD §0). Key from env/.env."""

    def __init__(self, model: str = "claude-haiku-4-5-20251001", max_retries: int = 4):
        self.model = model
        self.max_retries = max_retries
        self._client = None

    def _ensure(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise RuntimeError("anthropic SDK not installed — run: uv pip install -e '.[api]'") from e

            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY not set (put it in .env or the environment)")
            self._client = anthropic.Anthropic(api_key=key)

    def answer(self, context: str, query: str) -> str:
        self._ensure()
        last = None
        for attempt in range(self.max_retries):
            try:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=128,
                    system="Answer the question using only the context. Reply with the answer only, as briefly as possible.",
                    messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
                )
                return "".join(
                    b.text for b in msg.content if getattr(b, "type", None) == "text"
                ).strip()
            except Exception as e:  # transient (rate limit / overload): backoff and retry
                last = e
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise last  # unreachable


class CachingAnswerer:
    """Wrap any answerer with a persistent on-disk cache.

    Keyed by (backend, model, query, context) so reruns of a benchmark are free
    and don't re-bill the API. Thread-safe; the slow inner call runs outside the
    lock so concurrent workers don't serialize. Call ``flush()`` to persist.
    """

    def __init__(self, inner: Answerer, path: str = "results/answer_cache.json"):
        self.inner = inner
        self.path = path
        self.model = getattr(inner, "model", "")
        self._tag = f"{type(inner).__name__}:{self.model}"
        self._lock = threading.Lock()
        self._dirty = False
        self._cache: dict[str, str] = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    self._cache = json.load(fh)
            except (ValueError, OSError):
                self._cache = {}

    def _key(self, context: str, query: str) -> str:
        h = hashlib.sha1(f"{self._tag}\x00{query}\x00{context}".encode("utf-8"))
        return h.hexdigest()

    def answer(self, context: str, query: str) -> str:
        k = self._key(context, query)
        with self._lock:
            if k in self._cache:
                return self._cache[k]
        out = self.inner.answer(context, query)
        with self._lock:
            self._cache[k] = out
            self._dirty = True
        return out

    def flush(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self._cache, fh)
            self._dirty = False


def build_answerer(
    name: str = "extractive",
    model: str | None = None,
    cache: bool = True,
    cache_path: str = "results/answer_cache.json",
) -> Answerer:
    """Factory: pick a target backend (loading .env first), optionally cached.

    name: extractive (offline default) | anthropic/claude | openai.
    Falls back to the extractive target if an API key is missing.
    """
    load_dotenv()
    inner: Answerer
    if name in ("anthropic", "claude"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("[answerer] ANTHROPIC_API_KEY missing -> using offline extractive target")
            inner = ExtractiveAnswerer()
        else:
            inner = AnthropicAnswerer(model or "claude-haiku-4-5-20251001")
    elif name in ("openai", "gpt-4o-mini"):
        if not os.environ.get("OPENAI_API_KEY"):
            print("[answerer] OPENAI_API_KEY missing -> using offline extractive target")
            inner = ExtractiveAnswerer()
        else:
            inner = OpenAIAnswerer(model or "gpt-4o-mini")
    else:
        inner = ExtractiveAnswerer()

    # Caching only matters for the (slow, billable) non-deterministic backends.
    if cache and not isinstance(inner, ExtractiveAnswerer):
        return CachingAnswerer(inner, cache_path)
    return inner

"""Bear-2 (The Token Company) compressor wrapper, for the head-to-head benchmark.

Bear-2 is a query-agnostic, aggressiveness-driven token-deletion compressor. It
takes neither a token budget nor a query — so we sweep ``aggressiveness`` and plot
quality vs. the *actual* kept-ratio it returns, on the same axes as SIEVE.

Raw HTTP API (confirmed live):
    POST https://api.thetokencompany.com/v1/compress
    headers: Authorization: Bearer <key>,  Content-Type: application/json
    body:    {"model": "bear-2", "input": <text>,
              "compression_settings": {"aggressiveness": <float>}}
    resp:    {"output": <compressed text>, "output_tokens": int,
              "original_input_tokens": int, "compression_time": float}

Config from .env: ``TTC_API_KEY`` (or ``BEAR_API_KEY``), optional ``BEAR_API_URL``.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from .env import load_dotenv

_DEFAULT_URL = "https://api.thetokencompany.com/v1/compress"


class Bear2Compressor:
    def __init__(self, model: str = "bear-2", api_key: str | None = None,
                 base_url: str | None = None, max_retries: int = 7):
        load_dotenv()
        self.model = model
        self.api_key = api_key or os.environ.get("TTC_API_KEY") or os.environ.get("BEAR_API_KEY")
        self.url = base_url or os.environ.get("BEAR_API_URL") or _DEFAULT_URL
        self.max_retries = max_retries
        if not self.api_key:
            raise RuntimeError("TTC_API_KEY / BEAR_API_KEY not set (put it in .env)")

    def compress(self, text: str, aggressiveness: float) -> str:
        """Return Bear-2's compressed (deleted) text at the given aggressiveness."""
        body = json.dumps({
            "model": self.model, "input": text,
            "compression_settings": {"aggressiveness": aggressiveness},
        }).encode()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept-Encoding": "identity",
        }
        last = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read())["output"]
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and attempt < self.max_retries - 1:
                    time.sleep(min(2 ** attempt, 30))
                    last = e
                    continue
                raise
            except Exception as e:  # transient network
                last = e
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise last  # unreachable

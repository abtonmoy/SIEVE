"""Minimal .env loader (stdlib, no python-dotenv dependency).

Reads KEY=VALUE lines from a .env into ``os.environ`` without overriding values
already set in the real environment, then normalizes common key-name aliases to
the canonical names the SDKs expect (e.g. ``ANTHROPIC-API`` -> ``ANTHROPIC_API_KEY``).
Used so the Anthropic/OpenAI answer targets can pick up keys from a local .env.
Never prints values.
"""

from __future__ import annotations

import os

# Canonical name -> accepted aliases people commonly write in a .env.
_ALIASES: dict[str, list[str]] = {
    "ANTHROPIC_API_KEY": ["ANTHROPIC-API", "ANTHROPIC_API", "ANTHROPIC_KEY", "CLAUDE_API_KEY", "CLAUDE_KEY"],
    "OPENAI_API_KEY": ["OPENAI-API", "OPENAI_API", "OPENAI_KEY"],
}


def _normalize_aliases() -> None:
    """If a canonical key is unset but a known alias is present, copy it across."""
    for canonical, aliases in _ALIASES.items():
        if os.environ.get(canonical):
            continue
        for alias in aliases:
            val = os.environ.get(alias)
            if val:
                os.environ[canonical] = val
                break


def load_dotenv(path: str = ".env") -> bool:
    """Load ``path`` into os.environ (no override) + normalize aliases.

    Returns True if a .env file was read. Alias normalization runs regardless, so
    keys already exported under an alias in the real environment are picked up too.
    """
    read = False
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.lower().startswith("export "):
                    line = line[7:]
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
        read = True
    _normalize_aliases()
    return read

"""SIEVE — query-conditioned span compression for long-context LLM prompts.

Select the query-relevant sentences under a token budget and drop the rest,
verbatim. A trained cross-encoder reranker scores sentences against the query;
budgeted set-selection keeps the best ones with a redundancy penalty.

See docs/METHOD.md and docs/RESULTS.md.
"""

__version__ = "0.2.0"

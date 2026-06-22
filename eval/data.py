"""Dataset loaders (HLD §4.2).

Two sources:
  * A small built-in TOY split (pure Python, offline) so the harness runs anywhere
    with zero deps/network — used by default and in CI.
  * Optional HuggingFace ``datasets`` loaders for the real splits (CoQA/SQuAD/
    HotpotQA/LongBench), gated on the dependency.

An Example is (id, context, query, golds: list[str]).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Example:
    id: str
    context: str
    query: str
    golds: list[str]


# --------------------------------------------------------------------------- #
# Built-in toy split — small but exercises facts/numbers/needles/distractors.
# --------------------------------------------------------------------------- #

_TOY: list[Example] = [
    Example(
        "toy-1",
        "The Eiffel Tower is 330 metres tall. It was completed in 1889 for the "
        "World's Fair. The structure weighs about 10,100 tonnes and is located in "
        "Paris, France. It was the tallest man-made structure until 1930, when the "
        "Chrysler Building in New York surpassed it.",
        "How tall is the Eiffel Tower?",
        ["330 metres", "330 metres tall", "330"],
    ),
    Example(
        "toy-2",
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen "
        "using light energy. It occurs in the chloroplasts of plant cells. The "
        "green pigment chlorophyll absorbs light most strongly in the blue and red "
        "wavelengths. The process is essential for life on Earth.",
        "Which pigment absorbs light in photosynthesis?",
        ["chlorophyll"],
    ),
    Example(
        "toy-3",
        "The customer's order number is 48213. The package shipped on March 3rd via "
        "express courier and was delivered two days later. A refund of $42.50 was "
        "issued to the original card after the customer reported a damaged item.",
        "What was the refund amount?",
        ["$42.50", "42.50"],
    ),
    Example(
        "toy-4",
        "Mount Everest, at 8,849 metres, is Earth's highest mountain above sea "
        "level. K2 is the second highest at 8,611 metres. Kangchenjunga is third. "
        "The first confirmed summit of Everest was by Tenzing Norgay and Edmund "
        "Hillary in 1953.",
        "Who first summited Everest?",
        ["Tenzing Norgay and Edmund Hillary", "Tenzing Norgay", "Edmund Hillary"],
    ),
    Example(
        "toy-5",
        "In the meeting, Alice proposed migrating to PostgreSQL. Bob raised concerns "
        "about downtime. Carol suggested a phased rollout starting with the "
        "analytics service in Q3. The team agreed to Carol's plan and set a "
        "deadline of September 30th.",
        "What deadline did the team set?",
        ["September 30th", "September 30"],
    ),
    Example(
        "toy-6",
        "The recipe calls for 250 grams of flour, 2 eggs, 100 grams of sugar, and a "
        "pinch of salt. Bake at 180 degrees Celsius for 25 minutes. Let it cool "
        "before adding the chocolate glaze.",
        "At what temperature should it bake?",
        ["180 degrees Celsius", "180"],
    ),
    Example(
        "toy-7",
        "Jupiter is the largest planet in the Solar System, with a mass more than "
        "two and a half times that of all other planets combined. It has 95 known "
        "moons; the four largest are Io, Europa, Ganymede, and Callisto, discovered "
        "by Galileo in 1610.",
        "How many known moons does Jupiter have?",
        ["95", "95 known moons"],
    ),
    Example(
        "toy-8",
        "The API rate limit is 1000 requests per minute per API key. Exceeding it "
        "returns HTTP 429. Authentication uses bearer tokens passed in the "
        "Authorization header. Tokens expire after 24 hours.",
        "What HTTP status is returned when the rate limit is exceeded?",
        ["429", "HTTP 429"],
    ),
]


def toy_split() -> list[Example]:
    return list(_TOY)


# --------------------------------------------------------------------------- #
# Real splits via HuggingFace datasets (optional)
# --------------------------------------------------------------------------- #


def load(task: str, limit: int | None = 200) -> list[Example]:
    """Load a task split, falling back to the toy split if ``datasets`` is absent."""
    try:
        import datasets  # noqa: F401
    except Exception:
        return toy_split()[: limit or None]

    loaders = {
        "squad": _load_squad,
        "coqa": _load_coqa,
        "hotpotqa": _load_hotpotqa,
    }
    loader = loaders.get(task)
    if loader is None:
        return toy_split()[: limit or None]
    return loader(limit)


def _load_squad(limit: int | None) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad", split="validation")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        out.append(Example(row["id"], row["context"], row["question"], row["answers"]["text"]))
    return out


def _load_coqa(limit: int | None) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset("stanfordnlp/coqa", split="validation")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        # CoQA is conversational; use the first turn as a single-question proxy.
        q = row["questions"][0]
        a = row["answers"]["input_text"][0]
        out.append(Example(f"coqa-{i}", row["story"], q, [a]))
    return out


def hotpot_sentence_pairs(
    split: str = "train", limit_examples: int = 3000, neg_ratio: int = 3
) -> list[tuple[str, str, int]]:
    """Mine (query, sentence, label) pairs from HotpotQA gold supporting facts.

    label=1 if the sentence is a gold supporting fact for the question, else 0.
    Negatives are subsampled to ``neg_ratio`` per positive. Use ``split='train'``
    for training so the validation benchmark stays clean (no leakage).
    """
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    pairs: list[tuple[str, str, int]] = []
    for i, row in enumerate(ds):
        if i >= limit_examples:
            break
        q = row["question"]
        titles = row["context"]["title"]
        sents = row["context"]["sentences"]
        sup = set(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))
        pos, neg = [], []
        for title, slist in zip(titles, sents):
            for j, s in enumerate(slist):
                s = s.strip()
                if not s:
                    continue
                (pos if (title, j) in sup else neg).append((q, s, 1 if (title, j) in sup else 0))
        pairs.extend(pos)
        pairs.extend(neg[: max(1, len(pos) * neg_ratio)])  # deterministic negative subsample
    return pairs


def hotpot_documents(split: str = "train", limit: int = 2000) -> list[dict]:
    """Mine document-level training data for the context-aware sentence labeler.

    Returns {query, context, support_ranges} where context is built identically to
    the eval loader (``"\\n".join(" ".join(para) ...)``) and support_ranges are the
    char spans of the gold supporting sentences within it. Tokens overlapping a
    support range are the positive labels. Use split='train' (benchmark on
    validation) to avoid leakage.
    """
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    out: list[dict] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        titles, paras = row["context"]["title"], row["context"]["sentences"]
        sup = set(zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]))
        parts, ranges, pos = [], [], 0
        for p_idx, slist in enumerate(paras):
            if p_idx > 0:
                parts.append("\n")
                pos += 1
            for j, s in enumerate(slist):
                if j > 0:
                    parts.append(" ")
                    pos += 1
                start = pos
                parts.append(s)
                pos += len(s)
                if (titles[p_idx], j) in sup:
                    ranges.append((start, pos))
        out.append({"query": row["question"], "context": "".join(parts), "support_ranges": ranges})
    return out


def _load_hotpotqa(limit: int | None) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    out = []
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        context = "\n".join(" ".join(s) for s in row["context"]["sentences"])
        out.append(Example(row["id"], context, row["question"], [row["answer"]]))
    return out

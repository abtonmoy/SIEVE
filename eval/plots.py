"""The three money plots (HLD §4.3).

  1. Quality vs. tokens-kept — SIEVE Pareto-dominates per-token-threshold AND the
     other baselines. The SIEVE-vs-per_token_threshold gap is the architectural
     contribution, isolated.
  2. Query-conditioned vs. query-agnostic — sieve vs sieve_no_query.
  3. End-to-end latency vs. input size.

Reads the harness CSV with the stdlib (no pandas needed); renders PNGs via
matplotlib if available, otherwise prints an ASCII summary so the script always
produces something.
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict


def _load(csv_path: str) -> list[dict]:
    with open(csv_path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _mean_by(rows, key_method, x_field, y_field):
    """method -> sorted [(x_mean, y_mean)] aggregated over examples at each budget."""
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))  # method -> budget -> [x,y,n]
    for r in rows:
        b = r["budget_ratio"]
        cell = acc[r[key_method]][b]
        cell[0] += float(r[x_field])
        cell[1] += float(r[y_field])
        cell[2] += 1
    out = {}
    for method, by_b in acc.items():
        pts = [(x / n, y / n) for (x, y, n) in (by_b[b] for b in by_b)]
        out[method] = sorted(pts)
    return out


def _have_mpl() -> bool:
    try:
        import matplotlib  # noqa: F401

        return True
    except Exception:
        return False


def plot_quality_vs_tokens(csv_path: str, out: str = "results/plot_pareto.png") -> str:
    rows = _load(csv_path)
    series = _mean_by(rows, "method", "ratio", "score")
    if not _have_mpl():
        return _ascii("Plot 1 — quality vs tokens-kept", series, "ratio", "score")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in sorted(series):
        xs, ys = zip(*series[method])
        style = dict(marker="o")
        if method == "sieve":
            style.update(linewidth=3, color="crimson", zorder=5)
        elif method == "per_token_threshold":
            style.update(linewidth=2, linestyle="--", color="navy")
        ax.plot(xs, ys, label=method, **style)
    ax.set_xlabel("tokens kept (ratio of original)")
    ax.set_ylabel("answer score")
    ax.set_title("Quality vs. tokens kept — SIEVE vs. baselines (HLD §4.3, plot 1)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, out)
    return out


def plot_query_conditioning(csv_path: str, out: str = "results/plot_query.png") -> str:
    # Prefer the sentence-level pair (the winning method); fall back to token-level.
    all_rows = _load(csv_path)
    present = {r["method"] for r in all_rows}
    for on, off in (("sieve_sentence", "sieve_sentence_noq"), ("sieve", "sieve_no_query")):
        if on in present and off in present:
            pair = (on, off)
            break
    else:
        return "(plot 2 skipped: need a query-on/off method pair in the CSV)"
    rows = [r for r in all_rows if r["method"] in pair]
    series = _mean_by(rows, "method", "budget_ratio", "score")
    if not _have_mpl():
        return _ascii("Plot 2 — query-conditioned vs agnostic", series, "budget", "score")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in sorted(series):
        xs, ys = zip(*series[method])
        ax.plot(xs, ys, marker="o", label=method)
    ax.set_xlabel("budget (ratio)")
    ax.set_ylabel("answer score")
    ax.set_title("Query-conditioned vs. query-agnostic (HLD §4.3, plot 2)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, out)
    return out


def plot_latency(csv_path: str, out: str = "results/plot_latency.png") -> str:
    rows = _load(csv_path)
    series = _mean_by(rows, "method", "tokens_total", "latency_ms")
    if not _have_mpl():
        return _ascii("Plot 3 — latency vs input size", series, "tokens", "ms")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for method in sorted(series):
        pts = series[method]
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, label=method, s=18)
    ax.set_xlabel("input size (tokens)")
    ax.set_ylabel("end-to-end latency (ms)")
    ax.set_title("Latency vs. input size (HLD §4.3, plot 3)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, out)
    return out


def _save(fig, out: str) -> None:
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def _ascii(title: str, series: dict, xlabel: str, ylabel: str) -> str:
    lines = [f"\n{title}  ({ylabel} by {xlabel})"]
    for method in sorted(series):
        pts = "  ".join(f"{x:.2f}->{y:.2f}" for x, y in series[method])
        lines.append(f"  {method:22} {pts}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Render SIEVE money plots (HLD §4.3)")
    p.add_argument("csv", nargs="?", default="results/runs.csv")
    args = p.parse_args()
    for fn in (plot_quality_vs_tokens, plot_query_conditioning, plot_latency):
        print(f"[plots] {fn.__name__}: {fn(args.csv)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate results charts from results/*.json (via analyze.rows()).

Per metric, one PNG per workload group with one subplot per prompt size,
x = concurrency, one line per config:
  charts/decode_tps_{workload}.png    per-request decode tok/s (1000/TPOT p50)
  charts/agg_output_tps_{workload}.png aggregate output tok/s
  charts/ttft_p50_{workload}.png      TTFT p50 (ms)
  charts/tpot_{workload}.png          TPOT p50 with p99 whiskers (ms)
Plus charts/acceptance.png — mean acceptance length per spec-decode config.
"""
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyze

ROOT = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(ROOT, "charts")

METRICS = [
    ("per_req_decode_tps", "decode tok/s per request", "decode_tps"),
    ("agg_output_tps", "aggregate output tok/s", "agg_output_tps"),
    ("ttft_p50_ms", "TTFT p50 (ms)", "ttft_p50"),
]


def group(rows):
    """-> {workload: {config: {concurrency(int): row}}}"""
    g = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["workload"] == "sharegpt" or not str(r["run"]).isdigit():
            continue
        g[r["workload"]][r["config"]][int(r["run"])] = r
    return g


def plot_metric(rows, key, ylabel, tag):
    g = group(rows)
    for workload, configs in sorted(g.items()):
        fig, ax = plt.subplots(figsize=(8, 5))
        for config, by_c in sorted(configs.items()):
            xs = sorted(by_c)
            ys = [by_c[c][key] for c in xs]
            if all(v is None for v in ys):
                continue
            ax.plot(xs, ys, marker="o", label=config)
        ax.set_xlabel("concurrency")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} — {workload} input tokens")
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(CHARTS, f"{tag}_{workload}.png"), dpi=120)
        plt.close(fig)


def plot_tpot(rows):
    g = group(rows)
    for workload, configs in sorted(g.items()):
        fig, ax = plt.subplots(figsize=(8, 5))
        for config, by_c in sorted(configs.items()):
            xs, ys, lo, hi = [], [], [], []
            for c in sorted(by_c):
                p50, p99 = by_c[c]["tpot_p50_ms"], by_c[c]["tpot_p99_ms"]
                if p50 is None:
                    continue
                xs.append(c)
                ys.append(p50)
                lo.append(0)
                hi.append((p99 - p50) if p99 else 0)
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=4, label=config)
        ax.set_xlabel("concurrency")
        ax.set_ylabel("TPOT (ms), p50 with p99 whisker")
        ax.set_title(f"TPOT — {workload} input tokens")
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(CHARTS, f"tpot_{workload}.png"), dpi=120)
        plt.close(fig)


def plot_acceptance(rows):
    seen = {}
    for r in rows:
        if r["accept_len"] is not None:
            seen[r["config"]] = r["accept_len"]
    if not seen:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    configs = sorted(seen)
    ax.bar(configs, [seen[c] for c in configs])
    ax.set_ylabel("mean acceptance length (tokens)")
    ax.set_title("Speculative decoding acceptance")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS, "acceptance.png"), dpi=120)
    plt.close(fig)


def main():
    os.makedirs(CHARTS, exist_ok=True)
    rows = [r for r in analyze.rows() if r["run"] != "warmup"]
    if not rows:
        print("no results found")
        return
    for key, ylabel, tag in METRICS:
        plot_metric(rows, key, ylabel, tag)
    plot_tpot(rows)
    plot_acceptance(rows)
    print(f"charts written to {CHARTS}")


if __name__ == "__main__":
    main()

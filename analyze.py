#!/usr/bin/env python3
"""Parse results/*.json from vllm bench serve into a comparison table.

Outputs: results/summary.csv and a markdown table on stdout.
Per-request prefill tok/s = input_len / median TTFT.
Per-request decode tok/s  = 1000 / median TPOT.
Aggregate output tok/s    = vllm's reported output_throughput.
Spec-decode acceptance    = last "Mean acceptance length" from the server log scrape.
"""
import csv
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
RANDOM_INPUT_LEN = 1024  # sweep uses --random-input-len 1024


def metric(d, *names):
    for n in names:
        if n in d and d[n] is not None:
            return float(d[n])
    return None


def acceptance(config):
    path = os.path.join(RESULTS, f"{config}_acceptance.log")
    if not os.path.exists(path):
        return None
    vals = re.findall(r"Mean acceptance length:\s*([\d.]+)", open(path, errors="ignore").read())
    return float(vals[-1]) if vals else None


def rows():
    for path in sorted(glob.glob(os.path.join(RESULTS, "*_c*.json")) +
                       glob.glob(os.path.join(RESULTS, "*_sharegpt.json"))):
        fname = os.path.basename(path)[:-5]
        config, _, run = fname.rpartition("_c")
        kind = "sweep"
        if not config:  # sharegpt file
            config, _, kind = fname.rpartition("_")
            run = kind  # "sharegpt"
            kind = "sharegpt"
        try:
            d = json.load(open(path))
        except Exception as e:
            print(f"skip {fname}: {e}", file=sys.stderr)
            continue

        ttft_ms = metric(d, "median_ttft_ms", "p50_ttft_ms", "mean_ttft_ms")
        tpot_ms = metric(d, "median_tpot_ms", "p50_tpot_ms", "mean_tpot_ms")
        out_tps = metric(d, "output_throughput")
        in_toks = metric(d, "total_input_tokens")
        dur = metric(d, "duration")
        agg_prefill = (in_toks / dur) if (in_toks and dur) else None
        in_len = RANDOM_INPUT_LEN if kind == "sweep" else (in_toks / d["completed"] if in_toks and d.get("completed") else None)

        yield {
            "config": config,
            "run": run,
            "completed": d.get("completed"),
            "ttft_p50_ms": ttft_ms,
            "tpot_p50_ms": tpot_ms,
            "tpot_p99_ms": metric(d, "p99_tpot_ms"),
            "per_req_prefill_tps": (in_len / (ttft_ms / 1000)) if (ttft_ms and in_len) else None,
            "per_req_decode_tps": (1000 / tpot_ms) if tpot_ms else None,
            "agg_output_tps": out_tps,
            "agg_prefill_tps": agg_prefill,
            "accept_len": acceptance(config),
        }


def fmt(v, nd=1):
    return f"{v:.{nd}f}" if isinstance(v, float) else ("-" if v is None else str(v))


def main():
    rs = list(rows())
    if not rs:
        print("no results found")
        return
    cols = ["config", "run", "completed", "ttft_p50_ms", "tpot_p50_ms", "tpot_p99_ms",
            "per_req_prefill_tps", "per_req_decode_tps", "agg_output_tps",
            "agg_prefill_tps", "accept_len"]
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rs:
            w.writerow(r)

    hdr = ["config", "run", "n", "TTFT p50 ms", "TPOT p50 ms", "TPOT p99 ms",
           "prefill tok/s/req", "decode tok/s/req", "agg out tok/s", "agg prefill tok/s", "accept len"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rs:
        lines.append("| " + " | ".join([
            r["config"], str(r["run"]), fmt(r["completed"], 0),
            fmt(r["ttft_p50_ms"]), fmt(r["tpot_p50_ms"]), fmt(r["tpot_p99_ms"]),
            fmt(r["per_req_prefill_tps"]), fmt(r["per_req_decode_tps"]),
            fmt(r["agg_output_tps"]), fmt(r["agg_prefill_tps"]), fmt(r["accept_len"], 2),
        ]) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

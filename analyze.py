#!/usr/bin/env python3
"""Parse results/*.json from vllm bench serve into a comparison table.

Filename schemes:
  {config}_c{C}.json          short workload (1024-token inputs, legacy)
  {config}_s{SIZE}k_c{C}.json long workload (SIZEk-token inputs)
  {config}_sharegpt.json      sharegpt run

Outputs: results/summary.csv and a markdown table on stdout.
Per-request prefill tok/s = mean_input_len / median TTFT.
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


def metric(d, *names):
    for n in names:
        if n in d and d[n] is not None:
            return float(d[n])
    return None


def acceptance(config, workload):
    for path in (os.path.join(RESULTS, f"{config}_{workload}_acceptance.log"),
                 os.path.join(RESULTS, f"{config}_acceptance.log")):
        if os.path.exists(path):
            vals = re.findall(r"Mean acceptance length:\s*([\d.]+)", open(path, errors="ignore").read())
            if vals:
                return float(vals[-1])
    return None


def parse_name(fname):
    """-> (config, workload, run)"""
    if fname.endswith("_sharegpt"):
        return fname[: -len("_sharegpt")], "sharegpt", "sharegpt"
    head, _, conc = fname.rpartition("_c")
    if not head or not conc.isdigit():
        return None
    config, sep, size = head.rpartition("_story")
    if sep:
        return config, f"story{size}", conc
    config, sep, size = head.rpartition("_s")
    if sep and size.endswith("k"):
        return config, f"s{size}", conc
    return head, "short", conc


def rows():
    for path in sorted(glob.glob(os.path.join(RESULTS, "*_c*.json")) +
                       glob.glob(os.path.join(RESULTS, "*_sharegpt.json"))):
        fname = os.path.basename(path)[:-5]
        parsed = parse_name(fname)
        if not parsed:
            print(f"skip {fname}: unrecognized name", file=sys.stderr)
            continue
        config, workload, run = parsed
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
        completed = d.get("completed")
        agg_prefill = (in_toks / dur) if (in_toks and dur) else None
        mean_in_len = (in_toks / completed) if (in_toks and completed) else None

        yield {
            "config": config,
            "workload": workload,
            "run": run,
            "completed": completed,
            "mean_input_len": mean_in_len,
            "ttft_p50_ms": ttft_ms,
            "tpot_p50_ms": tpot_ms,
            "tpot_p99_ms": metric(d, "p99_tpot_ms"),
            "per_req_prefill_tps": (mean_in_len / (ttft_ms / 1000)) if (ttft_ms and mean_in_len) else None,
            "per_req_decode_tps": (1000 / tpot_ms) if tpot_ms else None,
            "agg_output_tps": out_tps,
            "agg_prefill_tps": agg_prefill,
            "accept_len": acceptance(config, workload),
        }


def fmt(v, nd=1):
    return f"{v:.{nd}f}" if isinstance(v, float) else ("-" if v is None else str(v))


def main():
    rs = [r for r in rows() if r["run"] != "warmup"]
    if not rs:
        print("no results found")
        return
    # sort: config, then concurrency (numeric, sharegpt last), then input size
    size_order = {"s8k": 0, "s32k": 1, "s64k": 2, "story8k": 0, "story64k": 2, "short": 3, "sharegpt": 4}
    rs.sort(key=lambda r: (r["config"],
                           int(r["run"]) if str(r["run"]).isdigit() else 999,
                           size_order.get(r["workload"], 9)))
    cols = ["config", "workload", "run", "completed", "mean_input_len", "ttft_p50_ms",
            "tpot_p50_ms", "tpot_p99_ms", "per_req_prefill_tps", "per_req_decode_tps",
            "agg_output_tps", "agg_prefill_tps", "accept_len"]
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rs:
            w.writerow(r)

    hdr = ["config", "workload", "c", "n", "in tok", "TTFT p50 ms", "TPOT p50 ms",
           "TPOT p99 ms", "prefill tok/s/req", "decode tok/s/req", "agg out tok/s",
           "agg prefill tok/s", "accept len"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rs:
        lines.append("| " + " | ".join([
            r["config"], r["workload"], str(r["run"]), fmt(r["completed"], 0),
            fmt(r["mean_input_len"], 0),
            fmt(r["ttft_p50_ms"]), fmt(r["tpot_p50_ms"]), fmt(r["tpot_p99_ms"]),
            fmt(r["per_req_prefill_tps"]), fmt(r["per_req_decode_tps"]),
            fmt(r["agg_output_tps"]), fmt(r["agg_prefill_tps"]), fmt(r["accept_len"], 2),
        ]) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

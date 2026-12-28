#!/usr/bin/env python3
"""Tables of the repeated-exchange runs (repeat.jsonl, one line per run in the order they ran):  python tables_repeat.py > tables-repeat.md"""
import json
import sys
from pathlib import Path

import numpy as np

MB = 1e6
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("repeat.jsonl")
runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
label = lambda r: "1" if r["keep_holes"] else "unset"
n = runs[0]["exchanges"]


def waits(r, exchange=None):
    return np.array([q["first_s"] - q["arrival_s"] for q in r["requests"]
                     if q["kind"] == "replacement" and exchange in (None, q["exchange"])])


def stages(r):
    """A stage per rebind: 0 until sixteen rows are bound, then the exchange it belongs to (an exchange starts when its
    first row leaves and ends with the rebind that binds its replacements), then one stage per step of the drain."""
    out, k, arrived, last, full = [], 0, True, 0, False
    for b in r["rebinds"]:
        if not full:
            out.append(0)
            full = b["kept"] + b["arriving"] == 16
            continue
        if not b["arriving"] and (arrived or (k > n and b["kept"] < last)):
            k, arrived = k + 1, False
        arrived, last = arrived or bool(b["arriving"]), b["kept"]
        out.append(k)
    return out


def cause(b):
    if b["time_capacity"][0] != b["time_capacity"][1]:
        return "time"
    if b["arriving"]:
        return "fit"
    return "empty" if b["kept"] * 3 < b["row_capacity"][0] else "runs"


CAUSES = dict(time="the time capacity grows", fit="arriving rows do not fit the row capacity",
              runs="more than four runs of occupied slots", empty="under a third of the row capacity in use")

print(f"### 1. What was asked: all KV copies of a run, and arrival to first token of its {runs[0]['replacements']} replacements "
      f"({n} exchanges of 16 -> 12 -> 16, then the drain; runs in the order they ran)\n")
print("| run | `DEEPINFER_Q8_KEEP_HOLES` | KV copies, MB | first token after arrival, s: p50 | p95 | max | mean | run s | tok/s | "
      "`peak_contiguous_kv_bytes`, MB | peak MLX bytes | swap growth MB |")
print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
stat = lambda w: f"{np.percentile(w, 50):.3f} | {np.percentile(w, 95):.3f} | {w.max():.3f} | {w.mean():.3f}"
for i, r in enumerate(runs, 1):
    assert r["all_length"] and r["max_rows"] == 16 and len(waits(r)) == r["replacements"], (r["all_length"], r["max_rows"])
    print(f"| {i} | {label(r)} | {r['copy_bytes']['total'] / MB:.1f} | {stat(waits(r))} | {r['seconds']:.1f} | {r['tok_s']:.2f} | "
          f"{r['peak_contiguous_kv_bytes'] / MB:.1f} | {r['peak_mlx_bytes']:,} | {r['swap_used_mb'][1] - r['swap_used_mb'][0]:.0f} |")
for arm in ("unset", "1"):
    pooled = [r for r in runs if label(r) == arm]
    if len(pooled) > 1:
        print(f"| both | {arm} | {np.mean([r['copy_bytes']['total'] for r in pooled]) / MB:.1f} | {stat(np.concatenate([waits(r) for r in pooled]))} | | | | | |")

print("\n### 2. Why rows were copied, MB (each rebind that copied, by the rule of `rebind` that made it copy)\n")
print("| run | `DEEPINFER_Q8_KEEP_HOLES` | " + " | ".join(CAUSES.values()) + " | the time capacity grows between rebinds | total | guard answers: yes / no |")
print("|---:|---|" + "---:|" * (len(CAUSES) + 2) + "---|")
for i, r in enumerate(runs, 1):
    by = {c: sum(b["copied_bytes"] for b in r["rebinds"] if b["copied_bytes"] and cause(b) == c) for c in CAUSES}
    outside, g = r["copy_bytes"]["outside_rebind"], r["guard_answers"]
    assert sum(by.values()) + outside == r["copy_bytes"]["total"]
    print(f"| {i} | {label(r)} | " + " | ".join(f"{by[c] / MB:.1f}" for c in CAUSES) + f" | {outside / MB:.1f} | {r['copy_bytes']['total'] / MB:.1f} | {sum(g)} / {len(g) - sum(g)} |")

last = max(stages(runs[0]))
names = ["start"] + [str(k) if k <= n else f"drain {k - n}" for k in range(1, last + 1)]
print("\n### 3. MB copied in `rebind`, by exchange (from its first departure to the rebind that binds its replacements)\n")
print("| run | `DEEPINFER_Q8_KEEP_HOLES` | " + " | ".join(names) + " |")
print("|---:|---|" + "---:|" * len(names))
for i, r in enumerate(runs, 1):
    s = stages(r)
    assert max(s) == last
    print(f"| {i} | {label(r)} | " + " | ".join(f"{sum(b['copied_bytes'] for b, k in zip(r['rebinds'], s) if k == j) / MB:.1f}" for j in range(last + 1)) + " |")

print("\n### 4. First token after arrival, mean of the four replacements of an exchange, s\n")
print("| run | `DEEPINFER_Q8_KEEP_HOLES` | " + " | ".join(map(str, range(1, n + 1))) + " |")
print("|---:|---|" + "---:|" * n)
for i, r in enumerate(runs, 1):
    print(f"| {i} | {label(r)} | " + " | ".join(f"{waits(r, k).mean():.2f}" for k in range(1, n + 1)) + " |")

print("\n### 5. Every rebind (rows kept + arriving, row capacity before > after, MB copied, ms; `G` where the guard was asked)\n")
for i, r in enumerate(runs, 1):
    line = " · ".join(f"{b['kept']}+{b['arriving']} {b['row_capacity'][0]}>{b['row_capacity'][1]} {b['copied_bytes'] / MB:.1f} {1000 * b['seconds']:.0f}"
                     + ("".join(" G:yes" if a else " G:no" for a in b["guard"])) for b in r["rebinds"])
    print(f"- run {i}, `{label(r)}`: {line}")

texts = [[q["text"] for q in sorted(r["requests"], key=lambda q: q["request"])] for r in runs]
print(f"\nResponse texts of the {len(runs[0]['requests'])} requests are the same in all {len(runs)} runs: {all(t == texts[0] for t in texts)}.")

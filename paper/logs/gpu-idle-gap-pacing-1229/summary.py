"""Recompute every number in README.md. Run from the repository root: python paper/logs/<this folder>/summary.py"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
from deepinfer_mac.scaling import extract_second_half_samples, plan_next_start_stages  # noqa: E402

RUNS = json.loads((HERE / "runs.json").read_text())


def load(name):
    return json.loads((HERE / "runs" / f"{name}.json").read_text())


def steps(run):
    rows = []
    for line in (HERE / "runs" / f"{run}.log").open():
        m = re.match(r"([\d.]+) \[single\] step\s+(\d+)/\d+:\s+([\d.]+)s .*SSD ([\d.]+) GB \(wait ([\d.]+)s", line)
        rows.append([float(x) for x in m.groups()])
    return np.array(rows)                       # end time, step, seconds, GB read, seconds blocked on reads


def trace(run, side="m4"):
    rows = [json.loads(x) for x in gzip.open(HERE / "traces" / f"{run}.{side}.jsonl.gz", "rt") if x.endswith("}\n")]
    return rows[0]["dvfs_raw"]["GPU"], [r for r in rows if "t" in r]


def gpu(run, a, b, side="m4"):
    """Residency-weighted MHz while the GPU was on, share of time on, GPU W, joules (CPU + GPU + DRAM)."""
    dv, rows = trace(run, side)
    f = on = act = sec = w = j = 0.0
    for r in rows:
        if a <= r["t"] <= b:
            dt, g = r["dt"], r["GPUPH"]
            sec += dt
            w += r["W_GPU"] * dt
            j += (r["W_GPU"] + r["W_CPU"] + (r.get("W_DRAM") or 0.0)) * dt
            act += g["active"] * dt
            for k, v in g["res"].items():
                if k.startswith("P"):
                    f += dv[int(k[1:])] / 1e6 * v * dt
                    on += v * dt
    return f / on, act / sec, w / sec, j


def label(r):
    return "off" if not r["gap_ms"] else f"{r['gap_ms']} ms / {r['every_s']:g} s"


def groups(kind, **eq):
    out = {}
    for r in RUNS:
        if r["kind"] == kind and all(r[k] == v for k, v in eq.items()):
            out.setdefault(label(r), []).append(r["id"])
    return out


def sd(x):
    return f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}"


print("## M4 alone, 128 steps (steps 9-127 for the step columns)")
off_by_step = None
for arm, ids in groups("single").items():
    js, st = [load(i) for i in ids], [steps(i) for i in ids]
    g = [gpu(i, s[8, 0], s[-1, 0]) for i, s in zip(ids, st)]
    x = np.concatenate([s[9:] for s in st])
    print(f"{arm:14s} n={len(ids)} tok/s {sd([j['tok_s_all'] for j in js])} {[j['tok_s_all'] for j in js]} | step p50 {np.median(x[:, 2]):.2f} "
          f"p95 {np.percentile(x[:, 2], 95):.2f} p99 {np.percentile(x[:, 2], 99):.2f} s | engine p99 {[j['tpot_p99_s'] for j in js]} | read wait {x[:, 4].mean():.2f} s "
          f"| gap per step {np.mean([j['gpu_idle_gap_s'] for j in js]):.3f} s | GPU {np.mean([v[0] for v in g]):.0f} MHz, on {np.mean([v[1] for v in g]):.2f}, {np.mean([v[2] for v in g]):.2f} W "
          f"| J/token {np.mean([gpu(i, s[0, 0] - s[0, 2], s[-1, 0])[3] / j['tokens'] for i, s, j in zip(ids, st, js)]):.4f}")

print("\n## M4 alone, the slowest 2 % of those steps")
for arm, ids in groups("single").items():
    x = []
    for i in ids:
        s = steps(i)
        for t, k, d, gb, w in s[9:]:
            x.append((d, w, gb, gpu(i, t - d, t)[0]))
    x = np.array(x)
    top = x[np.argsort(-x[:, 0])[: max(3, len(x) // 50)]]
    slow = x[:, 3] < 1200
    print(f"{arm:14s} n={len(x)} below 1200 MHz {slow.mean():.0%} | slowest: {[f'{d:.1f} s, wait {w:.1f}, {m:.0f} MHz' for d, w, _, m in top]} | median {np.median(x[:, 0]):.2f} s, wait {np.median(x[:, 1]):.2f}, {np.median(x[:, 3]):.0f} MHz")

print("\n## M4 alone, 4 steps")
for arm, ids in groups("single-short").items():
    js = [load(i) for i in ids]
    print(f"{arm:14s} n={len(ids)} tok/s {sd([j['tok_s_all'] for j in js])} {[j['tok_s_all'] for j in js]} | p99 {[j['tpot_p99_s'] for j in js]} | gap per step {[j['gpu_idle_gap_s'] for j in js]}")

print("\n## Two Macs, 2 waves x 64 steps, gap on the M4 only")
for split in (31, 29):
    for arm, ids in groups("two-mac", m4_layers=split).items():
        a, b = [load(f"{i}.r0") for i in ids], [load(f"{i}.r1") for i in ids]
        plan = [plan_next_start_stages(extract_second_half_samples([dict(r, layers=r["stage_layers"]) for r in p])) for p in zip(a, b)]
        print(f"{split}/{48 - split} {arm:14s} n={len(ids)} tok/s {sd([r['tok_s_all'] for r in b])} {[r['tok_s_all'] for r in b]} | itl p50 {np.mean([r['itl_p50_s'] for r in b]):.2f} p99 {np.mean([r['itl_p99_s'] for r in b]):.2f} "
              f"| tpot p99 {np.mean([r['tpot_p99_s'] for r in b]):.2f} {[r['tpot_p99_s'] for r in b]} | M4 stage {np.mean([r['stage_s'] for r in a]):.3f} (gap {np.mean([r['gpu_idle_gap_s'] for r in a]):.3f}) idle {np.mean([r['idle_s'] for r in a]):.3f} "
              f"| M1 stage {np.mean([r['stage_s'] for r in b]):.3f} | next split {[p['spec'] for p in plan]} predicted {[round(p['predicted_slowest_s'], 3) for p in plan]} slowest now {[round(p['baseline_slowest_s'], 3) for p in plan]}")

print("\n## DeepSeek-V4.1-Flash, whole model, M4 alone, one request, 120 tokens")
for arm, ids in groups("deepseek").items():
    js = [load(i) for i in ids]
    d = [np.diff(j["t"]) for j in js]
    print(f"{arm:14s} n={len(ids)} s/token {[round(float(x.mean()), 3) for x in d]} tokens 61-120 {[round(float(x[60:].mean()), 3) for x in d]} p99 {[round(float(np.percentile(x, 99)), 3) for x in d]} hit rate {[j['stats']['expert_hit_rate'] for j in js]} GB read {[j['stats']['expert_GB_read'] for j in js]}")

print("\n## Tokens")
for key in ("deepseek", "single", "single-short"):
    print(key, {r["tokens_sha256"] for r in RUNS if r["kind"] == key})
for split in (31, 29):
    print(f"two-mac {split}/{48 - split}", {r["tokens_sha256"] for r in RUNS if r["kind"] == "two-mac" and r["m4_layers"] == split})

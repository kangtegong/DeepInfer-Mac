#!/usr/bin/env python3
"""Tables of the M4 256-row accounting runs (logs/<id>-<off|on|timed>-c<GiB>.log, tokens/<same>.npz):  python tables.py > tables.md

Each run is `qwen_slab_engine.py single <slab> --rows 256 --prompts 16 --steps 24 --cache-gb <GiB>` with PIPE_TEMP=0,
started through window_count.py, which counts what `_gather_window` returns (off: the option unset, nothing counted).
"""
import glob
import json
import os
import re
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
STEPS = 24


def load():
    runs = []
    for log in sorted(glob.glob(os.path.join(D, "logs", "*.log"))):
        name = os.path.basename(log)[:-4]
        if name == "run":
            continue
        ident, mode, cache = re.match(r"(\w+)-(off|on|timed)-c([\d.]+)$", name).groups()
        text = open(log).read()
        result = json.loads(next(l for l in text.splitlines() if l.startswith('{"mode"')))
        window = json.loads(next(l for l in text.splitlines() if l.startswith("gather_window "))[len("gather_window "):])
        steps = [float(x) for x in re.findall(r"step\s+\d+/\d+:\s+([\d.]+)s", text)]
        dump = glob.glob(os.path.join(D, "tokens", name + ".npz"))
        tokens = np.load(dump[0])["tokens"][0] if dump else None  # (steps, rows)
        runs.append(dict(id=ident, mode=mode, cache=float(cache), result=result, window=window, steps=steps, tokens=tokens))
    return runs


def gb(x):
    return x / 1e9


runs = load()
MODE = {"off": "unset", "on": "on", "timed": "on, each gather evaluated alone"}


def half(r):
    v = r["steps"][len(r["steps"]) // 2:]
    return sum(v) / len(v)


print("### 1. Speed (second half of the 24 steps, 256 rows)\n")
print("| run | option | cache GiB | tok/s | s per step | SSD GB read per step |")
print("|---|---|---:|---:|---:|---:|")
for r in runs:
    print(f"| {r['id']} | {MODE[r['mode']]} | {r['cache']:g} | {r['result']['tok_s_second_half']:.1f} | {half(r):.2f} | {r['result']['ssd_gb_per_step']:.2f} |")

print("\n### 2. What the option launches in a decode step (mean of steps 12-23; a step is 48 layers x 2,048 pairs = 98,304 pairs)\n")
print("| run | cache GiB | launches: as is / view / gathered | pairs in gathered launches | distinct slots gathered | weight GB gathered "
      "| s waiting in `mx.eval` of the gathers | pairs added by repeating | s per step: unset | on | this run |")
print("|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|")
for r in runs:
    ps = r["window"].get("per_step")
    if not ps:
        continue
    sel = ps[12:]
    m = lambda k: sum(x[k] for x in sel) / len(sel)
    other = lambda mode: " / ".join(f"{half(x):.2f}" for x in runs if x["mode"] == mode and x["cache"] == r["cache"])
    print(f"| {r['id']} | {r['cache']:g} | {m('as_is_launches'):.1f} / {m('view_launches'):.1f} / {m('gathered_launches'):.1f} | "
          f"{100 * m('gathered_pairs') / m('pairs'):.1f}% | {m('gathered_slots'):,.0f} | {gb(m('gathered_weight_bytes')):.2f} | "
          f"{m('gather_eval_s'):.3f} | {sum(x['repeated_pairs_added'] for x in ps[1:])} | "
          f"{other('off')} | {other('on')} | {half(r):.2f} |")

print("\nThe `mx.eval` wait also covers whatever the GPU had queued before the gathers, so it is not the time of the copy "
      "alone and does not give the speed of either kernel (see `bench/` for the kernel alone).")
print("\n### 3. Whole run (the prefill of the 16 prompts and the 24 steps)\n")
print("| run | cache GiB | pairs | launches: as is / view / gathered | weight GB gathered | s waiting in `mx.eval` of the gathers | launches with repeated pairs | pairs added by repeating |")
print("|---|---:|---:|---|---:|---:|---:|---:|")
for r in runs:
    w = r["window"]
    if not w["launches"]:
        continue
    secs = f"{w['gather_eval_s']:.2f}" if "gather_eval_s" in w else "–"
    print(f"| {r['id']} | {r['cache']:g} | {w['pairs']:,} | {w['as_is_launches']:,} / {w['view_launches']:,} / {w['gathered_launches']:,} | "
          f"{gb(w['gathered_weight_bytes']):.1f} | {secs} | {w['repeated_launches']} | {w['repeated_pairs_added']} |")
first = [r["window"]["per_step"][0] for r in runs if r["window"].get("per_step")]
if first:
    print(f"\nThe repeated pairs are all before the end of step 0 (the prefill and the first step): {[x['repeated_pairs_added'] for x in first]} in the runs with per-step counts.")

print("\n### 4. Generated tokens (greedy; 16 prompts × 16 copies, 24 steps)\n")
groups = {}
for r in runs:
    groups.setdefault(("unset" if r["mode"] == "off" else "on", r["cache"]), []).append(r)
print("| option | cache GiB | runs | distinct outputs | the 16 copies of every prompt identical |")
print("|---|---:|---:|---:|---|")
rep = {}
for (mode, cache), rs in sorted(groups.items()):
    outs = {x["tokens"].tobytes() for x in rs}
    copies = all((x["tokens"].reshape(STEPS, 16, 16) == x["tokens"].reshape(STEPS, 16, 16)[:, :1]).all()
                 or (x["tokens"].reshape(STEPS, 16, 16) == x["tokens"].reshape(STEPS, 16, 16)[:, :, :1]).all() for x in rs)
    rep[(mode, cache)] = rs[0]["tokens"]
    print(f"| {mode} | {cache:g} | {len(rs)} ({', '.join(x['id'] for x in rs)}) | {len(outs)} | {'yes' if copies else 'no'} |")


def compare(a, b):
    same = a == b
    rows_equal = same.all(axis=0)  # per row
    # rows are 16 prompts x 16 copies; a prompt is equal when all of its rows are
    per_prompt = None
    for shape in ((16, 16), ):
        m = rows_equal.reshape(shape)
        per_prompt = max(int(m.all(axis=0).sum()), int(m.all(axis=1).sum()))
    diff_steps = np.where(~same.all(axis=1))[0]
    return 100.0 * same.mean(), per_prompt, (int(diff_steps[0]) if diff_steps.size else None)


print("\n| compared | tokens equal % | prompts with every token equal, of 16 | first step that differs |")
print("|---|---:|---:|---:|")
caches = sorted({c for _, c in rep})
pairs = [(f"cache {c:g} GiB: unset vs on (same budget)", ("unset", c), ("on", c)) for c in caches]
pairs += [(f"{m}: cache {caches[0]:g} vs {caches[-1]:g} GiB", (m, caches[0]), (m, caches[-1])) for m in ("unset", "on")]
for label, a, b in pairs:
    pct, prompts, step = compare(rep[a], rep[b])
    print(f"| {label} | {pct:.2f} | {prompts} | {'–' if step is None else step} |")

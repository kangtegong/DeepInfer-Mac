"""The engine of this PR on the M4 alone with the GPU's clock held: python tables.py > tables.md (reads the d5.* and d9.* files here)."""
import gzip
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
IDLE = ("OFF", "IDLE", "DOWN")
soc, hz = [], []
for f in sorted(HERE.glob("d*.soc.jsonl.gz")):
    for line in gzip.open(f, "rt"):
        d = json.loads(line)
        if "meta" in d:
            hz = d["dvfs_raw"]["GPU"]
        elif "GPUPH" in d:
            soc.append(d)


def gpu(t0, t1):
    g = [x for x in soc if t0 <= x["t"] <= t1]
    tot = sum(x["dt"] for x in g) or 1e-9
    res = {}
    for x in g:
        for k, v in x["GPUPH"]["res"].items():
            res[k] = res.get(k, 0) + v * x["dt"] / tot
    on = {k: v for k, v in res.items() if k not in IDLE}
    son = sum(on.values()) or 1e-9
    w = lambda key: sum(x.get(key, 0) * x["dt"] for x in g) / tot
    return dict(mhz=sum(hz[min(len(hz) - 1, int(k[1:]))] / 1e6 * v for k, v in on.items()) / son, on=son, w_gpu=w("W_GPU"), w_p=w("W_PCPU"))


helpers = [json.loads(line) for f in sorted(HERE.glob("d*.helpers.jsonl")) for line in f.read_text().splitlines()]
rx = re.compile(r"^(\d+\.\d+) \[single\] step\s+(\d+)/(\d+):\s+([\d.]+)s \(\s*([\d.]+) tok/s\) \| SSD ([\d.]+) GB \(wait ([\d.]+)s\)")
mean = lambda xs: sum(xs) / len(xs)
print("# The gather window on the M4 alone, with and without the GPU's clock held\n")
print("Printed by `tables.py` from the files in this folder (December 27, `d5.sh`; chains `d5` and `d9`). Engine of this PR (`106213a`), Qwen3-30B-A3B, "
      "256 rows, 0.6 GiB slab, 24 steps, M4 alone; second half = steps 13–24. The second process only sleeps 20 µs at a time "
      "(`ext_helper2.py sleep`); #39's log shows that such a process keeps the M4's GPU at its top clock.\n")
print("| beside the engine | `DEEPINFER_QWEN_GATHER_WINDOW` | chain, run | tok/s, second half | step, s | read wait per step, s | GB read per step | GPU MHz | GPU powered | GPU W | P cluster W | helper: wakes per second, share of one core |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
rows = {}
first = lambda p: float(p.read_text().split(" ", 1)[0])  # each line starts with its wall-clock time
for f in sorted(HERE.glob("d*.win-*.log"), key=first):
    m = re.fullmatch(r"win-(off|on)-(none|sleep)-(\d+)", f.name.split(".")[1])
    steps = [(float(x[1]), int(x[2]), float(x[4]), float(x[6]), float(x[7])) for x in (rx.match(line) for line in f.read_text().splitlines()) if x]
    late = [s for s in steps if s[1] >= 13]
    g = [gpu(t - s, t) for t, i, s, gb, wait in late]
    h = next((x for x in helpers if x["t_start"] < late[0][0] < x["t_end"]), None)
    tok = len(late) * 256 / sum(s[2] for s in late)
    rows.setdefault((m[2], m[1]), []).append((tok, mean([x["mhz"] for x in g])))
    print(f"| {'nothing' if m[2] == 'none' else 'a process that sleeps 20 µs at a time'} | {m[1]} | `{f.name.split('.')[0]}`, {m[3]} | {tok:.1f} | {mean([s[2] for s in late]):.2f} | {mean([s[4] for s in late]):.2f} | "
          f"{mean([s[3] for s in late]):.2f} | {mean([x['mhz'] for x in g]):.0f} | {mean([x['on'] for x in g]):.2f} | {mean([x['w_gpu'] for x in g]):.2f} | {mean([x['w_p'] for x in g]):.2f} | "
          f"{'' if h is None else '{:,}, {:.1f} %'.format(h['loops_per_s'], 100 * h['cpu_share'])} |")
rng = lambda xs, f="{:.1f}": f.format(xs[0]) if min(xs) == max(xs) else f"{f.format(min(xs))}–{f.format(max(xs))}"
print("\n| beside the engine | as is: tok/s (GPU MHz) | with the window: tok/s (GPU MHz) |")
print("|---|---|---|")
for kind, name in (("none", "nothing"), ("sleep", "a process that sleeps 20 µs at a time")):
    cell = lambda v: f"{rng([x[0] for x in v])} ({rng([x[1] for x in v], '{:.0f}')})" if v else "–"
    print(f"| {name} | {cell(rows.get((kind, 'off')))} | {cell(rows.get((kind, 'on')))} |")

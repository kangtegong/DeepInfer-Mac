"""Tables of the helper runs: python tables.py > tables.md (reads the d*.* files in this folder)."""
import glob
import gzip
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
IDLE = ("OFF", "IDLE", "DOWN")


def load_soc(tag):
    soc, hz = [], []
    for line in gzip.open(HERE / f"{tag}.soc.jsonl.gz", "rt"):
        d = json.loads(line)
        if "meta" in d:
            hz = d["dvfs_raw"]["GPU"]
        elif "GPUPH" in d:
            soc.append(d)
    return soc, hz


SOC = {Path(f).name.split(".")[0]: load_soc(Path(f).name.split(".")[0]) for f in sorted(glob.glob(str(HERE / "d*.soc.jsonl.gz")))}


def gpu(tag, t0, t1):
    soc, hz = SOC[tag]
    g = [x for x in soc if t0 <= x["t"] <= t1]
    tot = sum(x["dt"] for x in g) or 1e-9
    res = {}
    for x in g:
        for k, v in x["GPUPH"]["res"].items():
            res[k] = res.get(k, 0) + v * x["dt"] / tot
    on = {k: v for k, v in res.items() if k not in IDLE}
    son = sum(on.values()) or 1e-9
    w = lambda key: sum(x.get(key, 0) * x["dt"] for x in g) / tot
    return dict(mhz=sum(hz[min(len(hz) - 1, int(k[1:]))] / 1e6 * v for k, v in on.items()) / son, top=on.get("P15", 0) / son, on=son,
                w_gpu=w("W_GPU"), w_p=w("W_PCPU"), w_e=w("W_ECPU"), p_on=sum(x["PCPU"]["active"] * x["dt"] for x in g) / tot,
                e_on=sum(x["ECPU"]["active"] * x["dt"] for x in g) / tot)


def helpers(tag):
    f = HERE / f"{tag}.helpers.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []


def helper_at(tag, t):
    return next((h for h in helpers(tag) if h["t_start"] < t < h["t_end"]), None)


def where(h):
    if h is None:
        return "", ""
    p, e = h["p_cpu_s"], h["e_cpu_s"]
    place = "P cores" if e < 0.05 * (p + e) else "E cores" if p < 0.05 * (p + e) else f"E cores for {100 * e / (p + e):.0f} % of its CPU time"
    return f"{place}, {100 * h['cpu_share']:.1f} % of one core", f"{h['loops_per_s']:,}" if h["mode"] == "sleep" else "–"


KIND = {"none": "nothing", "sleep": "sleeps 20 µs at a time", "spin": "never sleeps", "sleep-bg": "sleeps 20 µs at a time, `taskpolicy -b`",
        "spin-bg": "never sleeps, `taskpolicy -b`"}


def label(kind):
    m = re.fullmatch(r"sleep(\d+)", kind)
    return f"sleeps {int(m[1]) if int(m[1]) < 1000 else int(m[1]) // 1000} {'µs' if int(m[1]) < 1000 else 'ms'} at a time" if m else KIND[kind]


def order(kind):
    m = re.fullmatch(r"sleep(\d+)", kind)
    return (1, int(m[1])) if m else (0, 0) if kind == "none" else (1, 20) if kind == "sleep" else (2, list(KIND).index(kind))


print("# A helper process beside streamed GPU work on a base M4: tables\n")
print("Printed by `tables.py` from the files in this folder (December 27; `d1.sh`, `d3.sh`–`d6.sh` and `d7.sh` (chains `d8`, `d9a`) and `d10.sh` (`d10`–`d12`) are the chains that produced them).\n")
print("## The pacing probe (`bench_gpu_idle_gap.py --patterns io8`, 40 s after 15 s idle) beside one other process\n")
print("| beside the probe | where it ran | its wakes per second | ms per unit, seconds 2–8 | after second 25 | GPU MHz, 2–8 s → after 25 s | top state after, % of on-time | GPU powered, 2–8 s → after | GPU W, 2–8 s → after | P cluster awake after second 25, share of time | E cluster awake | P cluster W | GPU W in the idle before | chain | note |")
print("|---|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|---:|---|---|")
probes = []
for f in glob.glob(str(HERE / "d*.probe-*.json")):
    tag, kind = Path(f).name.split(".")[0], Path(f).name.split("probe-")[1][:-5]
    doc = json.loads(Path(f).read_text())
    if doc["seconds"] > 60:  # the long runs have their own table at the end
        continue
    p = doc["patterns"]["io8"]
    probes.append((order(kind), tag, kind, p))
for _, tag, kind, p in sorted(probes, key=lambda x: (x[0], x[1])):
    h = helper_at(tag, p["rows"][5]["t"])
    place, wakes = where(h)
    a, b = p["first"], p["last"]
    t0 = p["rows"][0]["t"] - 1.0
    idle = gpu(tag, t0 - 13, t0 - 1)  # the idle before the pattern: is anything else using the GPU?
    note = f"other GPU work was running: the GPU drew {idle['w_gpu']:.1f} W in the idle before the pattern; not used" if idle["w_gpu"] > 1.0 else ""
    after = gpu(tag, t0 + 26, t0 + 40)
    name = label(kind) if tag != "d6" else "nothing; a model download left running on this Mac (six worker threads)"
    print(f"| {name} | {place} | {wakes} | {a['unit_ms']:.1f} | {b['unit_ms']:.1f} | {a['gpu_mhz']:.0f} → {b['gpu_mhz']:.0f} | {b['gpu_top_state_pct']:.0f} | "
          f"{a['gpu_on']:.2f} → {b['gpu_on']:.2f} | {a['gpu_w']:.1f} → {b['gpu_w']:.1f} | {after['p_on']:.2f} | {after['e_on']:.2f} | {after['w_p']:.2f} | {idle['w_gpu']:.2f} | `{tag}` | {note} |")

ARM = {"plain": "nothing", "none": "nothing", "always": "nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout", "tick": "nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal", "ticker": "sleeps 20 µs at a time", "sleep": "sleeps 20 µs at a time", "gap": "nothing; one 200 ms sleep per 3 s between tokens",
       "spec0": "nothing; speculative reads off (`SPEC_K = 0`)", "sleep-bg": "sleeps 20 µs at a time, `taskpolicy -b`", "spin": "never sleeps", "spin-bg": "never sleeps, `taskpolicy -b`"}
print("\n## DeepSeek-V4.1-Flash, layers 0–9, real weights: batch-1 decode of a fixed 64-token text, three passes in a row\n")
print("8 GiB expert cache, engine at `cfabcb3` unmodified, `ds_layers.py`. `wall` includes the 200 ms sleeps of the gap arm.\n")
print("| beside the engine | chain | pass | starts, s after the first | ms per token | wall | compute thread GHz (P cores) | its CPU ms per token | waits for Metal per token | median wait, ms | GPU MHz | top state, % of on-time | GPU W | P cluster W | experts picked (sha) |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
decode = {}
for f in sorted(glob.glob(str(HERE / "d*.jsonl"))):
    tag = Path(f).name.split(".")[0]
    if Path(f).name != f"{tag}.jsonl":
        continue
    arm, first, run = None, None, 0
    for line in Path(f).read_text().splitlines():
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if r.get("kind") == "setup":
            arm, first, run = r["arm"], None, run + 1
            continue
        if "ms_per_token" not in r:
            continue
        first = first if first is not None else r["t_start"]
        g = gpu(tag, r["t_start"], r["t_end"])
        wall = (r["t_end"] - r["t_start"]) * 1e3 / r.get("tokens", 64)
        decode.setdefault(ARM[arm], []).append((tag, run, r["index"], r["ms_per_token"], wall, g["mhz"]))
        print(f"| {ARM[arm]} | `{tag}` | {r['index']} | {r['t_start'] - first:.1f} | {r['ms_per_token']:.1f} | {wall:.1f} | {r['p_ghz']:.2f} | {r['cpu_ms_per_token']:.1f} | "
              f"{r['waits_per_token']:.0f} | {r['wait_median_ms']:.2f} | {g['mhz']:.0f} | {100 * g['top']:.0f} | {g['w_gpu']:.2f} | {g['w_p']:.2f} | {r['picks_sha']} |")
rng = lambda xs, f="{:.1f}": f.format(xs[0]) if len(xs) == 1 or min(xs) == max(xs) else f"{f.format(min(xs))}–{f.format(max(xs))}"
print("\n| beside the engine | runs | ms per token, first two passes | third pass (from second 18 on) | third pass, wall | GPU MHz, first two → third |")
print("|---|---:|---|---|---|---|")
for name, rows in decode.items():
    early, late = [r for r in rows if r[2] < 2], [r for r in rows if r[2] == 2]
    print(f"| {name} | {len(late)} | {rng([r[3] for r in early])} | {rng([r[3] for r in late])} | {rng([r[4] for r in late])} | "
          f"{rng([r[5] for r in early], '{:.0f}')} → {rng([r[5] for r in late], '{:.0f}')} |")

print("\n## Qwen3-30B-A3B, the long setting of this PR on the M4 alone (256 rows, 0.6 GiB slab, 64 steps)\n")
print("| arm | beside the engine | chain | tok/s, steps 1–8 | tok/s, steps 9–64 | step, s | read wait, s | GPU MHz | top state, % of on-time | GPU W | P cluster W | steps with reads under 3.6 GB/s |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
rx = re.compile(r"^(\d+\.\d+) \[single\] step\s+(\d+)/(\d+):\s+([\d.]+)s \(\s*([\d.]+) tok/s\) \| SSD ([\d.]+) GB \(wait ([\d.]+)s\)")
for f in sorted(glob.glob(str(HERE / "d*.qwen-*.log"))):
    tag = Path(f).name.split(".")[0]
    m = re.fullmatch(r"qwen-(nogap|gap)-(.+)-(\d+)", Path(f).name.split(".")[1])
    steps = [(float(x[1]), int(x[2]), float(x[4]), float(x[6]), float(x[7])) for x in (rx.match(line) for line in Path(f).read_text().splitlines()) if x]
    late = [s for s in steps if s[1] >= 9]
    g = [gpu(tag, t - s, t) for t, i, s, gb, wait in late]
    mean = lambda xs: sum(xs) / len(xs)
    print(f"| {'one 200 ms gap per 3 s' if m[1] == 'gap' else 'no gap'} | {label(m[2])} | `{tag}` | {8 * 256 / sum(s[2] for s in steps[:8]):.1f} | {len(late) * 256 / sum(s[2] for s in late):.1f} | "
          f"{mean([s[2] for s in late]):.2f} | {mean([s[4] for s in late]):.2f} | {mean([x['mhz'] for x in g]):.0f} | {100 * mean([x['top'] for x in g]):.0f} | {mean([x['w_gpu'] for x in g]):.2f} | "
          f"{mean([x['w_p'] for x in g]):.2f} | {sum(1 for s in late if s[3] / max(s[4], 1e-9) < 3.6)} |")


# ---- long runs of the probe (d10.sh with SECS) ----
def long_runs():
    import bisect
    print("\n## The probe for 9 and 20 minutes (`d10.sh`, `SECS=1200` and `SECS=540`), the model download left running\n")
    print("Seconds after second 25. \"Full\" = a 0.25 s sample in which the GPU was powered 97 % of the time or more: the probe alone "
          "keeps it powered 71–92 %, so such a sample means other work was on the GPU (the Mac was as its user left it; macOS media analysis was running when checked at 08:18, after `d12`). "
          "A fast spell is a run of seconds under 30 ms per unit that starts under 22 ms.\n")
    print("| chain | beside the probe | seconds | mean ms per unit | seconds under 22 ms | seconds at 40 ms or more | GPU MHz | fast spells: number, length in s | spells with a full sample in the 3 s before their start | GPU W in the idle before |")
    print("|---|---|---:|---:|---:|---:|---:|---|---:|---:|")
    for f in sorted(HERE.glob("d1[0-9].probe-*.json")):
        tag, kind = f.name.split(".")[0], f.name.split(".")[1].replace("probe-", "")
        rows = json.loads(f.read_text())["patterns"]["io8"]["rows"]
        late = [r for r in rows if r["since_s"] > 25]
        if len(late) < 300:
            continue
        s = SOC[tag][0]
        ts = [x["t"] for x in s]
        powered = lambda x: 1 - sum(v for k, v in x["GPUPH"]["res"].items() if k in IDLE)
        spells, i = [], 0
        while i < len(late):
            if late[i]["unit_ms"] < 22 and (i == 0 or late[i - 1]["unit_ms"] >= 22):
                j = i
                while j < len(late) and late[j]["unit_ms"] < 30:
                    j += 1
                if i > 0:  # a spell that starts inside the window
                    before = s[bisect.bisect_left(ts, late[i]["t"] - 4.0):bisect.bisect_right(ts, late[i]["t"])]
                    spells.append((j - i, any(powered(x) >= 0.97 for x in before)))
                i = j
            else:
                i += 1
        t0 = rows[0]["t"] - rows[0]["since_s"]
        a = gpu(tag, late[0]["t"], late[-1]["t"])
        idle = gpu(tag, t0 - 12, t0 - 1)
        name = "nothing" if kind == "none" else label(kind)
        lens = sorted(n for n, _ in spells)
        print(f"| `{tag}` | {name} | {len(late)} | {sum(r['unit_ms'] for r in late) / len(late):.1f} | {sum(r['unit_ms'] < 22 for r in late)} | "
              f"{sum(r['unit_ms'] >= 40 for r in late)} | {a['mhz']:.0f} | {len(spells)}{', ' + str(lens[0]) + '–' + str(lens[-1]) if lens else ''} | "
              f"{sum(1 for _, full in spells if full)} of {len(spells)} | {idle['w_gpu']:.2f} |")


long_runs()

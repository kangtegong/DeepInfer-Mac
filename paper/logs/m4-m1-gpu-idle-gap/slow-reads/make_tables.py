#!/usr/bin/env python3
"""Tables of the slow-read section, printed from the files in this folder.

    python make_tables.py > tables.md

engine/   two instrumented engine runs on the M4 (s1, s2): every os.preadv of the engine (start, end, bytes, thread,
          offset, file), the block driver's counters at 10 Hz, the SoC trace, the engine's log
reader/   the model-free reader (tools/ssd_read_probe.py), 180 s per run, with the same samplers
sets.json the spans the reader was pointed at, and the runs in the order they ran
"""
import bisect
import gzip
import json
import re
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
SETS = json.loads((HERE / "sets.json").read_text())
SLOW_MS, PRE_MS = 8.0, 7.3  # a second is slow when the median preadv took longer than 8 ms
SINGLE = re.compile(r"^(\d+\.\d+) \[single\] step +(\d+)/\d+: +([\d.]+)s .*SSD ([\d.]+) GB \(wait ([\d.]+)s\)")
IDLE = ("OFF", "IDLE", "DOWN")


def reads_of(folder, tag):
    with gzip.open(HERE / folder / f"{tag}.reads.txt.gz", "rt") as f:
        return sorted(tuple(float(x) if i < 2 else int(x) for i, x in enumerate(l.split())) for l in f)


def drive_of(folder, tag):
    disk = [json.loads(l) for l in open(HERE / folder / f"{tag}.disk.jsonl") if l.startswith("{")]
    main = max(range(len(disk[0]["drivers"])), key=lambda i: disk[-1]["drivers"][i].get("Bytes (Read)", 0) - disk[0]["drivers"][i].get("Bytes (Read)", 0))
    return [(d["t"], d["drivers"][main]) for d in disk if len(d["drivers"]) > main]


def counter(series, key, t):
    """A drive counter at time t, linearly interpolated between two samples."""
    ts = [x[0] for x in series]
    i = bisect.bisect_left(ts, t)
    if i <= 0:
        return series[0][1].get(key, 0)
    if i >= len(ts):
        return series[-1][1].get(key, 0)
    (t0, a), (t1, b) = series[i - 1], series[i]
    return a.get(key, 0) + (b.get(key, 0) - a.get(key, 0)) * (t - t0) / (t1 - t0)


def soc_of(folder, tag):
    soc, hz = [], []
    for l in open(HERE / folder / f"{tag}.soc.jsonl"):
        d = json.loads(l)
        if "meta" in d:
            hz = d["dvfs_raw"].get("GPU", [])
        elif "GPUPH" in d:
            soc.append(d)
    return soc, hz


def seconds(reads):
    """Per whole second of a run: (median ms, p90 ms, GB) of the preadv calls that ended in it."""
    t0, sec = reads[0][0], {}
    for r in reads:
        sec.setdefault(int(r[1] - t0), []).append(r)
    out = {}
    for s, rs in sec.items():
        if s < max(sec):
            lat = sorted((r[1] - r[0]) * 1e3 for r in rs)
            out[s] = (median(lat), lat[int(0.9 * len(lat))], sum(r[2] for r in rs) / 1e9)
    return t0, out


# ------------------------------------------------------------------------------ the engine runs


def engine_steps(tag):
    steps = [(float(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5])) for m in (SINGLE.match(l) for l in open(HERE / "engine" / f"{tag}.log", errors="replace")) if m]
    reads, series = reads_of("engine", tag), drive_of("engine", tag)
    soc, hz = soc_of("engine", tag)
    starts, rows = [r[0] for r in reads], []
    for te, n, dur, gb, wait in steps:
        t0 = te - dur
        sel = reads[bisect.bisect_left(starts, t0):bisect.bisect_left(starts, te)]
        if not sel:
            continue
        lat = sorted((r[1] - r[0]) * 1e3 for r in sel)
        ev = sorted([(r[0], 1) for r in sel] + [(min(r[1], te), -1) for r in sel])
        active, area, cur, last = 0.0, 0.0, 0, ev[0][0]
        for t, d in ev:  # time with a read in flight, and how many were in flight over that time
            if cur > 0:
                active += t - last
                area += cur * (t - last)
            cur += d
            last = t
        delta = lambda key: counter(series, key, te) - counter(series, key, t0)
        g = [x for x in soc if t0 <= x["t"] <= te]
        total = sum(x["dt"] for x in g) or 1e-9
        res = {}
        for x in g:
            for k, v in x["GPUPH"]["res"].items():
                res[k] = res.get(k, 0.0) + v * x["dt"] / total
        on = {k: v for k, v in res.items() if k not in IDLE}
        mhz = sum(hz[min(len(hz) - 1, int(k[1:]))] / 1e6 * v for k, v in on.items()) / (sum(on.values()) or 1e-9)
        nand = [x["temp_c"]["nand"] for x in soc if t0 - 1 <= x["t"] <= te + 1 and x.get("temp_c") and "nand" in x["temp_c"]]
        eng, ops = sum(r[2] for r in sel), delta("Operations (Read)")
        rows.append(dict(tag=tag, n=n, dur=dur, rate=gb / wait if wait else 0, eng=eng, drive=delta("Bytes (Read)"), write=delta("Bytes (Write)"), calls=len(sel),
                         med=median(lat), p90=lat[int(0.9 * len(lat))], inflight=area / active if active else 0, active=active,
                         msop=delta("Total Time (Read)") / ops / 1e6 if ops else 0, mhz=mhz, nand=max(nand) if nand else float("nan")))
    return rows, reads


def engine_table():
    rows, totals = [], []
    for tag in SETS["engine"]:
        r, reads = engine_steps(tag)
        rows += r
        totals.append(f"`{tag}`: {len(r)} steps, {len(reads):,} `preadv` calls, {sum(x[2] for x in reads) / 1e9:.1f} GB")
    top = [r for r in rows if r["mhz"] >= 1200]
    groups = (("slow (under 3.6 GB/s)", [r for r in top if r["rate"] < 3.6]), ("usual (4.2 GB/s or more)", [r for r in top if r["rate"] >= 4.2]))
    out = ["; ".join(totals) + f". Steps with the GPU at 1200 MHz or more: {len(top)}.", "",
           "| steps | n | blocked-read rate, GB/s | engine read, GB | drive read, GB | drive wrote, MB | `preadv` median, ms | p90, ms | reads in flight | time with a read in flight, s of step | drive time per read op, ms | NAND °C |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for name, grp in groups:
        m = lambda k: median(r[k] for r in grp)
        out.append(f"| {name} | {len(grp)} | {m('rate'):.2f} | {m('eng') / 1e9:.2f} | {m('drive') / 1e9:.2f} | {m('write') / 1e6:.0f} | {m('med'):.2f} | {m('p90'):.2f} | {m('inflight'):.2f} | "
                   f"{m('active'):.2f} of {m('dur'):.2f} | {m('msop'):.2f} | {m('nand'):.0f} |")
    slow = sorted((r["tag"], r["n"]) for r in groups[0][1])
    out += ["", "Slow steps: " + ", ".join(f"`{t}` step {n}" for t, n in slow) + "."]
    return "\n".join(out)


def engine_timeline(tag, lo, hi, width=5):
    reads, series = reads_of("engine", tag), drive_of("engine", tag)
    soc, _ = soc_of("engine", tag)
    t0 = reads[0][0]
    out = [f"`{tag}`, seconds {lo} to {hi} of the run in bins of {width} s.", "",
           "| s | `preadv` calls | median, ms | p90, ms | engine read, GB/s | drive time per read op, ms | drive wrote, MB/s | NAND °C | thermal pressure |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in range(lo, hi, width):
        sel = [r for r in reads if t0 + a <= r[1] < t0 + a + width]
        if not sel:
            continue
        lat = sorted((r[1] - r[0]) * 1e3 for r in sel)
        d = lambda key: counter(series, key, t0 + a + width) - counter(series, key, t0 + a)
        g = [x for x in soc if t0 + a <= x["t"] < t0 + a + width]
        nand = [x["temp_c"]["nand"] for x in g if x.get("temp_c") and "nand" in x["temp_c"]]
        press = [x["pressure"] for x in g if "pressure" in x]
        ops = d("Operations (Read)")
        out.append(f"| {a}–{a + width} | {len(sel)} | {median(lat):.2f} | {lat[int(0.9 * len(lat))]:.2f} | {sum(r[2] for r in sel) / 1e9 / width:.2f} | "
                   f"{d('Total Time (Read)') / ops / 1e6 if ops else 0:.2f} | {d('Bytes (Write)') / 1e6 / width:.1f} | {max(nand) if nand else float('nan'):.0f} | {max(press) if press else 0} |")
    return "\n".join(out)


# ------------------------------------------------------------------------------ the reader runs


def reader_run(run):
    tag = run["tag"]
    reads, series = reads_of("reader", tag), drive_of("reader", tag)
    t0, sec = seconds(reads)
    slow = sorted(s for s in sec if sec[s][0] > SLOW_MS)
    pre = [s for s in sec if sec[s][1] > PRE_MS and s not in slow]
    usual = [s for s in sec if s not in slow and s not in pre]
    drive = (counter(series, "Bytes (Read)", reads[-1][1]) - counter(series, "Bytes (Read)", t0)) / 1e9
    soc, _ = soc_of("reader", tag)
    nand = [x["temp_c"]["nand"] for x in soc if x.get("temp_c") and "nand" in x["temp_c"]]
    per = {}
    for s in sec:
        a, b = t0 + s, t0 + s + 1
        d = lambda key: counter(series, key, b) - counter(series, key, a)
        ops = d("Operations (Read)")
        per[s] = dict(write=d("Bytes (Write)") / 1e6, other=(d("Bytes (Read)") - sec[s][2] * 1e9) / 1e6, msop=d("Total Time (Read)") / ops / 1e6 if ops else 0)
    others = [json.loads(l) for l in open(HERE / "reader" / f"{tag}.others.jsonl") if l.startswith("{")]
    movers = {}
    for p in others:
        if int(p["t"] - t0) in slow:
            for name, mb in p["moved_mb"].items():
                movers[name] = movers.get(name, 0) + mb
    clusters = []
    for x in slow:  # slow seconds at most two apart are one cluster
        if clusters and x - clusters[-1][1] <= 2:
            clusters[-1][1] = x
        else:
            clusters.append([x, x])
    return dict(run=run, t0=t0, sec=sec, slow=slow, pre=pre, usual=usual, clusters=[(a, b - a + 1) for a, b in clusters], probe=sum(r[2] for r in reads) / 1e9, drive=drive, nand=nand, per=per, movers=movers,
                unreadable=(others[0]["unreadable"], others[0]["readable"] + others[0]["unreadable"]) if others else (0, 0))


def reader_tables():
    runs = [reader_run(r) for r in SETS["runs"]]
    passes = {k: v.get("passes_before", 0.0) for k, v in SETS["sets"].items()}
    m = lambda r, idx, k: f"{median(r['sec'][s][k] for s in idx):.2f}" if idx else "-"
    a = ["| run | span | span GB | read by the reader, GB | read from the drive, GB | passes over the span before → after | slow seconds of 180 | first slow second (passes by then) | usual seconds: median ms / p90 ms / GB/s | slow seconds: median ms / GB/s | NAND °C |",
         "|---|---|---:|---:|---:|---|---:|---|---|---|---|"]
    b = ["| run | span | seconds: usual / slow | drive wrote, MB/s: usual / slow | drive read beyond the reader, MB/s: usual / slow | drive time per read op, ms: usual / slow | "
         "processes other than the reader that moved 1 MB or more in a slow second, MB over the run | processes not readable without root |", "|---|---|---|---|---|---|---|---|"]
    by_set = {}
    d = ["| run | span | clusters of slow seconds (slow seconds at most 2 s apart) |", "|---|---|---|"]
    for r in runs:
        run, name = r["run"], r["run"]["set"]
        span = SETS["sets"][name]["span_gb"]
        cached = abs(r["probe"] - r["drive"]) > 0.02 * r["probe"]
        before = passes[name]
        passes[name] = after = before + r["drive"] / span
        known = "passes_before" in SETS["sets"][name]
        show = (lambda x: f"{x:.0f}") if known else (lambda x: f"n+{x:.0f}")
        if cached:
            a.append(f"| `{run['tag']}` | {name} | {span:.1f} | {r['probe']:.1f} | {r['drive']:.1f} | {show(before)} → {show(after)} | not counted: {100 * (1 - r['drive'] / r['probe']):.0f}% of the bytes came from the page cache | | | | {r['nand'][0]:.0f}–{r['nand'][-1]:.0f} |")
            continue
        first = f"{r['slow'][0]} ({show(before + (after - before) * r['slow'][0] / len(r['sec']))})" if r["slow"] else "-"
        a.append(f"| `{run['tag']}` | {name} | {span:.1f} | {r['probe']:.1f} | {r['drive']:.1f} | {show(before)} → {show(after)} | {len(r['slow'])} | {first} | "
                 f"{m(r, r['usual'], 0)} / {m(r, r['usual'], 1)} / {m(r, r['usual'], 2)} | {m(r, r['slow'], 0)} / {m(r, r['slow'], 2)} | {r['nand'][0]:.0f}–{r['nand'][-1]:.0f} |")
        f = lambda idx, k, fn=mean: f"{fn(r['per'][s][k] for s in idx):.2f}" if idx else "-"
        fast = [s for s in r["sec"] if s not in r["slow"]]
        b.append(f"| `{run['tag']}` | {name} | {len(fast)} / {len(r['slow'])} | {f(fast, 'write')} / {f(r['slow'], 'write')} | {f(fast, 'other')} / {f(r['slow'], 'other')} | "
                 f"{f(fast, 'msop', median)} / {f(r['slow'], 'msop', median)} | {', '.join(f'{k} {v:.1f}' for k, v in sorted(r['movers'].items(), key=lambda kv: -kv[1])) or 'none'} | {r['unreadable'][0]} of {r['unreadable'][1]} |")
        by_set.setdefault(name, []).append((show(before), show(after), len(r["slow"])))
        if r["clusters"]:
            d.append(f"| `{run['tag']}` | {name} | " + ", ".join(f"{n} s from second {a}" for a, n in r["clusters"]) + " |")
    c = ["| span | what it is | slow seconds of 180 in each run, in order (passes over the span before → after) |", "|---|---|---|"]
    for name, rs in by_set.items():
        c.append(f"| {name} | {SETS['sets'][name]['what']} | " + "; ".join(f"{n} ({x} → {y})" for x, y, n in rs) + " |")
    lengths = sorted(n for r in runs for _, n in r["clusters"] if abs(r["probe"] - r["drive"]) <= 0.02 * r["probe"])
    d += ["", "Cluster lengths over all runs, s: " + ", ".join(str(n) for n in lengths) + "."]
    return "\n".join(a), "\n".join(b), "\n".join(c), "\n".join(d)


def main():
    print("# Slow reads on the M4: tables\n")
    print("Printed by `make_tables.py` from the files in this folder.\n")
    print("## The engine: slow steps against usual steps\n")
    print(engine_table() + "\n")
    print("## The engine: one episode second by second\n")
    for tag, lo, hi in SETS["timelines"]:
        print(engine_timeline(tag, lo, hi) + "\n")
    a, b, c, d = reader_tables()
    print("## The model-free reader: every run, in the order they ran\n")
    print("A second is slow when the median `preadv` in it took more than 8 ms. Passes are the bytes read from the drive divided by the span.\n")
    print(a + "\n")
    print("## The model-free reader: slow seconds by span\n")
    print(c + "\n")
    print("## The model-free reader: clusters\n")
    print(d + "\n")
    print("## The model-free reader: what else the drive did\n")
    print(b)


if __name__ == "__main__":
    main()

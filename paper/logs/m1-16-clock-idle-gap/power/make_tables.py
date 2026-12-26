"""Prints the tables of the keep-warm power run (unset, tick, read at a 9 GiB cache) from the files in this folder."""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("off", "tick", "read")


def load(path):
    return [json.loads(line) for line in path.open() if line.startswith("{")]


def pmu_means(telemetry):
    """(start, end, watts) for each stretch between two updates of the PMU's accumulator pair.

    The logger samples every 5 s, so an update seen at `ts` happened in the 5 s before it; `start` is the sample
    time of the earlier update and `end` that of the later one.
    """
    updates, last = [], None
    for x in telemetry:
        key = (x.get("acc_load"), x.get("acc_cnt"))
        if None not in key and key != last:
            updates.append((x["ts"], *key))
            last = key
    updates = updates[1:]  # the first entry is the logger's first sample, not an update
    return [(a[0], b[0], (b[1] - a[1]) / (b[2] - a[2]) / 1000) for a, b in zip(updates, updates[1:]) if b[2] > a[2]]


def inside(means, lo, hi):
    return [w for start, end, w in means if start - 5 >= lo and end <= hi]


def arms():
    out = []
    for path in sorted(HERE.glob("runs/p*-*.jsonl")):
        name, arm = path.stem.split("-")
        rows = load(path)
        head = next(r for r in rows if r["kind"] == "arm")
        runs = [r for r in rows if r["kind"] == "run"]
        timed = [r for r in runs if r["phase"] == "timed"]
        telemetry = load(HERE / f"telemetry-{name}.jsonl")
        means = pmu_means(telemetry)
        lo, hi = timed[0]["t_start"], timed[-1]["t_end"]
        samples = [x for x in telemetry if lo <= x["ts"] <= hi]
        perf = [r["compute_thread"]["performance"] for r in timed]
        tokens = sum(len(r["tokens"]) for r in timed)
        watts = inside(means, lo, hi)
        out.append(dict(
            name=name, arm=arm, head=head, runs=runs, timed=timed, lo=lo, hi=hi, watts=watts,
            idle=inside(means, telemetry[0]["ts"], head["t_load_start"]),  # kept for the first arm of a pass only, below
            tokens=tokens, wall_tok_s=tokens / (hi - lo),
            decode_tok_s=sum(len(r["tokens"]) - 1 for r in timed) / sum(r["decode_s"] for r in timed),
            first_s=mean(r["first_s"] for r in timed),
            ghz=sum(p["cycles"] for p in perf) / sum(p["cpu_s"] for p in perf) / 1e9,
            cores=sum(r["process_cpu_s"] for r in timed) / sum(r["t_end"] - r["t_start"] for r in timed),
            misses=sum(r["decode"]["misses"] + r["prefill"]["misses"] for r in timed),
            states=sorted({x["thermal_state"] for x in samples}),
            temps=[x["chassis_temp_c"] for x in samples if "chassis_temp_c" in x],
            swap=runs[-1]["swap_used_mb"] - head["swap_used_mb"], peak=max(r["peak_mlx_bytes"] for r in runs),
            guards=[r for r in rows if r["kind"] == "guard"], first_arm_start=head["t_load_start"]))
    for d in out:
        if d["first_arm_start"] != min(x["first_arm_start"] for x in out if x["name"] == d["name"]):
            d["idle"] = []
    return out


def per_arm(data):
    print("Timed phase of every arm (expert cache kept across requests, after one fill round of the six prompts):\n")
    print("| pass | arm | requests | tokens | decode tok/s | tokens per wall s | compute thread GHz on P cores | busy cores, whole process | "
          "expert misses | one-minute board W | mean W | J per token | thermal | chassis C |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|")
    for d in sorted(data, key=lambda d: (d["name"], d["first_arm_start"])):
        w = mean(d["watts"]) if d["watts"] else None
        print(f"| {d['name']} | {d['arm']} | {len(d['timed'])} | {d['tokens']} | {d['decode_tok_s']:.2f} | {d['wall_tok_s']:.2f} | {d['ghz']:.2f} | "
              f"{d['cores']:.2f} | {d['misses']} | {', '.join(f'{x:.1f}' for x in d['watts']) or '-'} | "
              + (f"{w:.1f} | {w / d['wall_tok_s']:.2f}" if w else "- | -")
              + f" | {'/'.join(d['states'])} | {d['temps'][0]} -> {d['temps'][-1]} |")
    print()


def summary(data):
    idle = [w for d in data for w in d["idle"]]
    print("Both passes together:\n")
    print("| arm | decode tok/s | tokens per wall s | board W | W above the idle board | J per token | J per token above idle |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    base = None
    for arm in ARMS:
        ds = [d for d in data if d["arm"] == arm]
        watts = [w for d in ds for w in d["watts"]]
        if not ds or not watts:
            continue
        tokens, wall = sum(d["tokens"] for d in ds), sum(d["hi"] - d["lo"] for d in ds)
        decode = sum(len(r["tokens"]) - 1 for d in ds for r in d["timed"]) / sum(r["decode_s"] for d in ds for r in d["timed"])
        w, rate = mean(watts), tokens / wall
        row = (decode, rate, w, w - mean(idle) if idle else float("nan"), w / rate, (w - mean(idle)) / rate if idle else float("nan"))
        base = base or row
        cells = [f"{v:.2f}" if arm == "off" else f"{v:.2f} ({v / b - 1:+.0%})" for v, b in zip(row, base)]
        print(f"| {arm} | " + " | ".join(cells) + " |")
    if idle:
        print(f"\nIdle board before the first arm of each pass: {', '.join(f'{w:.1f}' for w in idle)} W (one-minute means), mean {mean(idle):.1f} W.")
    print()


def checks(data):
    by_case = {}
    for d in data:
        for r in d["runs"]:
            by_case.setdefault(r["case"], set()).add(tuple(r["tokens"]))
    lengths = sorted({len(r["tokens"]) for d in data for r in d["runs"]})
    print("Checks:\n")
    print(f"- requests: {sum(len(d['runs']) for d in data)} in {len(data)} arms; tokens per request: {lengths}")
    print(f"- one token sequence per prompt across every arm and pass: { {k: len(v) == 1 for k, v in by_case.items()} }")
    print(f"- swap growth per arm, MB: {[round(d['swap'], 2) for d in data]}; guards tripped: {sum(len(d['guards']) for d in data)}")
    print(f"- peak MLX GiB per arm: {[round(d['peak'] / 2**30, 2) for d in data]}")
    print(f"- keep-warm mode the engine reported per arm: {[(d['name'], d['arm'], d['head']['keep_warm']) for d in data]}")
    print()


def background(data):
    """CPU share of the two macOS daemons that were busy beside the run, from 10-second samples of `ps`."""
    path = HERE / "background.tsv"
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    cols = lines[0].split("\t")
    rows = [dict(zip(cols, map(float, line.split("\t")))) for line in lines[1:]]
    print("Other work on the machine during each timed phase (10-second samples of `ps`, CPU % of one core, median / highest):\n")
    print("| pass | arm | samples | spotlightknowledged | mediaanalysisd | busiest other process |")
    print("|---|---|---:|---|---|---|")
    for d in sorted(data, key=lambda d: (d["name"], d["first_arm_start"])):
        seen = [r for r in rows if d["lo"] <= r["ts"] <= d["hi"]]
        cell = lambda key: f"{sorted(r[key] for r in seen)[len(seen) // 2]:.0f} / {max(r[key] for r in seen):.0f}"
        print(f"| {d['name']} | {d['arm']} | {len(seen)} | {cell('spotlightknowledged')} | {cell('mediaanalysisd')} | {cell('busiest_other')} |")
    print()


if __name__ == "__main__":
    data = arms()
    summary(data)
    per_arm(data)
    checks(data)
    background(data)

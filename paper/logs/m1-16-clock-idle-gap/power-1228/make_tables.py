"""Prints the tables of the December 28 power run (DEEPINFER_KEEP_WARM unset against 1, both orders) from this folder."""

import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ARMS = ("off", "tick")
LABEL = {"off": "unset", "tick": "`DEEPINFER_KEEP_WARM=1`"}


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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
    for path in sorted(HERE.glob("p[0-9]-*.jsonl")):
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
        busy = [x for x in load(HERE / f"busy-{name}.jsonl") if lo <= x["ts"] <= hi]
        out.append(dict(
            name=name, arm=arm, head=head, runs=runs, timed=timed, lo=lo, hi=hi, watts=inside(means, lo, hi),
            rest=inside(means, head["t_load_start"] - 180, head["t_load_start"]),
            tokens=tokens, wall_tok_s=tokens / (hi - lo),
            decode_tok_s=sum(len(r["tokens"]) - 1 for r in timed) / sum(r["decode_s"] for r in timed),
            ghz=sum(p["cycles"] for p in perf) / sum(p["cpu_s"] for p in perf) / 1e9,
            cores=sum(r["process_cpu_s"] for r in timed) / sum(r["t_end"] - r["t_start"] for r in timed),
            states=sorted({str(x["thermal_state"]) for x in samples}),
            temps=[x["chassis_temp_c"] for x in samples if "chassis_temp_c" in x],
            swap=runs[-1]["swap_used_mb"] - head["swap_used_mb"], peak=max(r["peak_mlx_bytes"] for r in runs),
            guards=[r for r in rows if r["kind"] == "guard"], start=head["t_load_start"], busy=busy))
    return sorted(out, key=lambda d: d["start"])


def per_arm(data):
    print("Every arm, in the order it ran. Each starts 180 s after the one before it ended (or after the pass began), fills the expert "
          "cache with one round of the six prompts, then is timed for 300 s plus the request in flight:\n")
    print("| pass | arm | timed s | requests | tokens | decode tok/s | tokens per wall s | one-minute board W | mean W | J per token | "
          "board W in the rest before | chassis °C, start → end | thermal state | compute thread GHz | busy cores, this process |")
    print("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|---:|---:|")
    for d in data:
        w = mean(d["watts"])
        print(f"| {d['name']} | {LABEL[d['arm']]} | {d['hi'] - d['lo']:.0f} | {len(d['timed'])} | {d['tokens']} | {d['decode_tok_s']:.2f} | "
              f"{d['wall_tok_s']:.2f} | {', '.join(f'{x:.1f}' for x in d['watts'])} | {w:.1f} | {w / d['wall_tok_s']:.2f} | "
              f"{', '.join(f'{x:.1f}' for x in d['rest']) or '-'} | {d['temps'][0]} → {d['temps'][-1]} | {'/'.join(d['states'])} | "
              f"{d['ghz']:.2f} | {d['cores']:.2f} |")
    print()


def summary(data):
    print("Both passes:\n")
    print("| arm | decode tok/s, pass 1 / 2 | board W, pass 1 / 2 | J per token, pass 1 / 2 | both passes: decode tok/s | board W | J per token |")
    print("|---|---|---|---|---:|---:|---:|")
    base = None
    for arm in ARMS:
        ds = [d for d in data if d["arm"] == arm]
        ds.sort(key=lambda d: d["name"])
        tokens, wall = sum(d["tokens"] for d in ds), sum(d["hi"] - d["lo"] for d in ds)
        decode = sum(len(r["tokens"]) - 1 for d in ds for r in d["timed"]) / sum(r["decode_s"] for d in ds for r in d["timed"])
        w = mean(x for d in ds for x in d["watts"])
        row = (decode, w, w / (tokens / wall))
        base = base or row
        both = [f"{v:.2f}" if arm == "off" else f"{v:.2f} ({v / b - 1:+.0%})" for v, b in zip(row, base)]
        per_pass = lambda f: " / ".join(f(d) for d in ds)
        print(f"| {LABEL[arm]} | " + per_pass(lambda d: f"{d['decode_tok_s']:.2f}") + " | " + per_pass(lambda d: f"{mean(d['watts']):.1f}")
              + " | " + per_pass(lambda d: f"{mean(d['watts']) / d['wall_tok_s']:.2f}") + " | " + " | ".join(both) + " |")
    print()


def checks(data):
    by_case = {}
    for d in data:
        for r in d["runs"]:
            by_case.setdefault(r["case"], set()).add(tuple(r["tokens"]))
    lengths = sorted({len(r["tokens"]) for d in data for r in d["runs"]})
    print("Checks:\n")
    print(f"- requests: {sum(len(d['runs']) for d in data)} in {len(data)} arms; tokens per request: {lengths}")
    print(f"- token sequences per prompt across every arm and pass: { {k: len(v) for k, v in by_case.items()} }")
    print(f"- swap growth per arm, MB: {[round(d['swap'], 2) for d in data]}; guards tripped: {sum(len(d['guards']) for d in data)}")
    print(f"- peak MLX GiB per arm: {[round(d['peak'] / 2**30, 2) for d in data]}")
    print(f"- helper the engine reported per arm: {[(d['name'], d['arm'], d['head']['keep_warm']) for d in data]}")
    print()


def background(data):
    print("Other work on the Mac during each timed phase (15-second samples of `ps`, % of one core, median / highest):\n")
    print("| pass | arm | samples | mediaanalysisd | spotlightknowledged | mds_stores | every other process | this process |")
    print("|---|---|---:|---|---|---|---|---|")
    for d in data:
        cell = lambda key: (lambda v: f"{median(v):.0f} / {max(v):.0f}")([x.get(key, 0.0) for x in d["busy"]])
        print(f"| {d['name']} | {LABEL[d['arm']]} | {len(d['busy'])} | {cell('mediaanalysisd')} | {cell('spotlightknowledged')} | "
              f"{cell('mds_stores')} | {cell('other')} | {cell('python')} |")
    print()


if __name__ == "__main__":
    data = arms()
    summary(data)
    per_arm(data)
    checks(data)
    background(data)

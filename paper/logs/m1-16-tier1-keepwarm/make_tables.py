"""Print the tables for the M1 16 GiB Tier 1 and keep-warm bench runs from the raw files in this folder."""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
G = 2**30


def tier1():
    runs = [[json.loads(line) for line in path.open()] for path in sorted((HERE / "tier1").glob("tier1*.jsonl"))]
    print(f"Tier 1: experiments/dosa_captured_ab.py, {len(runs)} runs of the unchanged command, median ms per run\n")
    print("| capture | keys | queries | arm | median ms | peak MLX GiB | exact dense IDs | exact captured IDs |")
    print("|---|---:|---:|---|---|---:|---|---|")
    for rows in zip(*runs):
        r = rows[0]
        assert all((x["capture"], x["mode"]) == (r["capture"], r["mode"]) for x in rows)
        print(f"| {r['capture']} | {r['keys']:,} | {r['queries']} | {r['mode']} | {', '.join(f'{x['median_ms']:.1f}' for x in rows)} | "
              f"{max(x['peak_mlx_bytes'] for x in rows) / G:.2f} | {all(x['exact_dense'] for x in rows)} | {all(x['exact_capture'] for x in rows)} |")
    print()


def tier1_compact():
    runs = [[json.loads(line) for line in path.open()] for path in sorted((HERE / "tier1").glob("tier1*.jsonl"))]
    arms = ("tiled", "chunked", "default", "early")
    print("Tier 1, one row per capture (median ms, run 1 / run 2):\n")
    print("| capture | keys | queries | " + " | ".join(f"{a} ms" for a in arms) + " | peak MLX GiB: tiled / chunked |")
    print("|---|---:|---:|" + "---:|" * (len(arms) + 1))
    captures = []
    for r in runs[0]:
        if r["capture"] not in captures:
            captures.append(r["capture"])
    for cap in captures:
        cell = {a: [next(x for x in rows if x["capture"] == cap and x["mode"] == a) for rows in runs] for a in arms}
        first = cell["tiled"][0]
        peak = lambda a: max(x["peak_mlx_bytes"] for x in cell[a]) / G
        print(f"| {cap.removesuffix('.npz')} | {first['keys']:,} | {first['queries']} | "
              + " | ".join(" / ".join(f"{x['median_ms']:.1f}" for x in cell[a]) for a in arms)
              + f" | {peak('tiled'):.2f} / {peak('chunked'):.2f} |")
    every = [x for rows in runs for x in rows]
    print(f"\n{len(every)} capture-and-arm rows over {len(runs)} runs; exact dense IDs in all: {all(x['exact_dense'] for x in every)}; "
          f"exact captured IDs in all: {all(x['exact_capture'] for x in every)}; trials per row: {len(every[0]['trials'])}\n")


def keepwarm():
    files = sorted((HERE / "keepwarm").glob("kw-r*.json")) + sorted((HERE / "keepwarm").glob("kw-long*.json"))
    print("Keep-warm bench: scripts/bench_keepwarm_vs_slack.py\n")
    print("Regime 1, 20 ms gaps, 60 bursts per arm:\n")
    print("| run | idle between bursts: mean / p50 / p95 ms | GPU keep-warm between bursts | speedup |")
    print("|---|---|---|---:|")
    for path in files:
        d = json.loads(path.read_text())
        r1 = d.get("regime1_subms_microburst_governor")
        if r1:
            a, b = r1["idle_sleep_between_microbursts"], r1["gpu_keep_warm_between_microbursts"]
            print(f"| {path.stem} | {a['mean_ms']:.2f} / {a['p50_ms']:.2f} / {a['p95_ms']:.2f} | {b['mean_ms']:.2f} / {b['p50_ms']:.2f} / {b['p95_ms']:.2f} | {r1['keep_warm_microburst_speedup_x']:.2f}x |")
    print("\nRegime 2, 2.9 TFLOP bursts with 1.6 s waits:\n")
    print("| run | cycles per arm | arm | second-half mean s | last-8 mean s | median s | bursts under 1.62 s: count, median s | "
          "bursts over 1.62 s: count, median s | thermal state | chassis C start / max |")
    print("|---|---:|---|---:|---:|---:|---|---|---|---|")
    for path in files:
        d = json.loads(path.read_text())
        r2 = d.get("regime2_sustained_fanless_stage") or d["regime2_sustained_stage"]
        for arm in ("thermal_slack_rest", "minimesh_gpu_keep_warm"):
            x = r2[arm]
            times = [r["active_s"] for r in x["trace"]]
            low, high = [t for t in times if t < 1.62], [t for t in times if t >= 1.62]
            states = sorted({r["thermal_state"] for r in x["trace"] if r["thermal_state"]})
            level = lambda v: f"{len(v)}, {median(v):.3f}" if v else "0"
            print(f"| {path.stem} | {x['cycles']} | {arm} | {x['steady_second_half_mean_active_s']:.4f} | {x['last8_mean_active_s']:.4f} | "
                  f"{median(times):.3f} | {level(low)} | {level(high)} | {'/'.join(states)} | {x['temp_start_c']} / {x['temp_max_c']} |")
        c = r2["comparison"]
        print(f"| {path.stem} | | keep-warm vs rest | {c['keep_warm_steady_slowdown_pct']:+.2f}% | {c['keep_warm_last8_slowdown_pct']:+.2f}% | | | | | |")
    print()


def power():
    """Whole-board power per arm from the 5-second telemetry logger that ran beside each bench.

    The PMU's AccumulatedSystemLoad / SystemLoadAccumulatorCount pair advances about once a minute, so two successive
    updates give a one-minute mean. The logger starts and stops with the bench, and the bench ends with the keep-warm
    arm, 80 s of cooling after the rest arm, so each arm's time window follows from the lengths of its cycles in the
    trace (plus about 0.1 s per in-loop telemetry sample). Only one-minute means that lie inside a window, 10 s away
    from its ends, are listed.
    """
    print("Whole-board power (AppleSmartBattery PowerTelemetryData, one-minute means inside each arm):\n")
    print("| run | arm | arm length s | one-minute means W | mean W | chassis C at arm start / end |")
    print("|---|---|---:|---|---:|---|")
    for path in sorted((HERE / "keepwarm").glob("telemetry-*.jsonl")):
        bench = HERE / "keepwarm" / f"kw-{path.stem.split('-', 1)[1]}.json"
        d = json.loads(bench.read_text())
        r2 = d.get("regime2_sustained_fanless_stage") or d["regime2_sustained_stage"]
        t = [json.loads(line) for line in path.open()]
        length = {arm: sum(r["active_s"] + r2[arm]["wait_window_s"] + (0.1 if r["thermal_state"] else 0.0) for r in r2[arm]["trace"])
                  for arm in ("thermal_slack_rest", "minimesh_gpu_keep_warm")}
        stop = t[-1]["ts"]
        warm = (stop - length["minimesh_gpu_keep_warm"], stop)
        rest = (warm[0] - 82 - length["thermal_slack_rest"], warm[0] - 82)
        updates, last = [], None
        for x in t:
            key = (x.get("acc_load"), x.get("acc_cnt"))
            if key != last:
                updates.append((x["ts"], *key))
                last = key
        updates = updates[1:]  # the first entry is the logger's first sample, not a PMU update
        for arm, (lo, hi) in (("thermal_slack_rest", rest), ("minimesh_gpu_keep_warm", warm)):
            means = [(b[1] - a[1]) / (b[2] - a[2]) / 1000 for a, b in zip(updates, updates[1:])
                     if a[0] >= lo + 10 and b[0] <= hi - 10 and b[2] > a[2]]
            inside = [x["chassis_temp_c"] for x in t if lo <= x["ts"] <= hi and "chassis_temp_c" in x]
            print(f"| {bench.stem} | {arm} | {hi - lo:.0f} | {', '.join(f'{m:.1f}' for m in means) or '-'} | "
                  f"{sum(means) / len(means):.1f} | {inside[0]} / {inside[-1]} |" if means else
                  f"| {bench.stem} | {arm} | {hi - lo:.0f} | - | - | {inside[0]} / {inside[-1]} |")
    print()


def versus_published():
    """This machine beside the log the repository publishes for the same script (a fanless M4 MacBook Air)."""
    cols = []
    published = HERE.parent / "keepwarm_vs_slack_m4.json"
    if published.exists():
        cols.append(("M4 Air, published", json.loads(published.read_text())))
    for path in sorted((HERE / "keepwarm").glob("kw-r*.json")) + sorted((HERE / "keepwarm").glob("kw-long*.json")):
        cols.append((path.stem, json.loads(path.read_text())))
    rows = {k: [] for k in ("regime 1: burst after 20 ms idle -> after GPU keep-warm, mean ms",
                            "regime 2: second-half burst, rest -> keep-warm, s",
                            "regime 2: last 8 bursts, rest -> keep-warm, s",
                            "regime 2: cycles per arm",
                            "regime 2: thermal samples not Nominal with keep-warm")}
    keys = list(rows)
    for _, d in cols:
        r1 = d.get("regime1_subms_microburst_governor")
        r2 = d.get("regime2_sustained_fanless_stage") or d["regime2_sustained_stage"]
        rest, warm, c = r2["thermal_slack_rest"], r2["minimesh_gpu_keep_warm"], r2["comparison"]
        rows[keys[0]].append(f"{r1['idle_sleep_between_microbursts']['mean_ms']:.2f} -> {r1['gpu_keep_warm_between_microbursts']['mean_ms']:.2f} "
                             f"({r1['keep_warm_microburst_speedup_x']:.2f}x)" if r1 else "")
        rows[keys[1]].append(f"{rest['steady_second_half_mean_active_s']:.3f} -> {warm['steady_second_half_mean_active_s']:.3f} ({c['keep_warm_steady_slowdown_pct']:+.1f}%)")
        rows[keys[2]].append(f"{rest['last8_mean_active_s']:.3f} -> {warm['last8_mean_active_s']:.3f} ({c['keep_warm_last8_slowdown_pct']:+.1f}%)")
        rows[keys[3]].append(str(rest["cycles"]))
        states = [r["thermal_state"] for r in warm["trace"] if r["thermal_state"]]
        rows[keys[4]].append(f"{sum(x != 'Nominal' for x in states)} of {len(states)}")
    print("This machine beside the published log:\n")
    print("| | " + " | ".join(name for name, _ in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k, v in rows.items():
        print(f"| {k} | " + " | ".join(v) + " |")
    print()


def levels():
    """Regime 2 bursts land on two levels on this machine; count the slow ones by what came just before the burst."""
    runs = sorted((HERE / "keepwarm").glob("kw-r*.json")) + sorted((HERE / "keepwarm").glob("kw-long*.json"))
    print("Regime 2, bursts of 1.62 s or more, by whether the script sampled telemetry just before the burst:\n")
    print("| run | arm | all bursts | after a telemetry sample | otherwise | bursts over 1.75 s |")
    print("|---|---|---:|---:|---:|---:|")
    total = {}
    for path in runs:
        d = json.loads(path.read_text())
        r2 = d.get("regime2_sustained_fanless_stage") or d["regime2_sustained_stage"]
        for arm in ("thermal_slack_rest", "minimesh_gpu_keep_warm"):
            trace = r2[arm]["trace"]
            after = [b["active_s"] for a, b in zip(trace, trace[1:]) if a["thermal_state"]]
            plain = [b["active_s"] for a, b in zip(trace, trace[1:]) if not a["thermal_state"]]
            row = (sum(t >= 1.62 for t in after), len(after), sum(t >= 1.62 for t in plain), len(plain),
                   sum(r["active_s"] > 1.75 for r in trace), len(trace), sum(r["active_s"] >= 1.62 for r in trace))
            total[arm] = [x + y for x, y in zip(total.get(arm, [0] * 7), row)]
            print(f"| {path.stem} | {arm} | {row[6]} of {row[5]} | {row[0]} of {row[1]} | {row[2]} of {row[3]} | {row[4]} of {row[5]} |")
    for arm, row in total.items():
        print(f"| all | {arm} | {row[6]} of {row[5]} | {row[0]} of {row[1]} | {row[2]} of {row[3]} | {row[4]} of {row[5]} |")
    print()


def quarters():
    path = HERE / "keepwarm" / "kw-long.json"
    if not path.exists():
        return
    r2 = json.loads(path.read_text())["regime2_sustained_stage"]
    print("200-cycle run by quarter (50 cycles each):\n")
    print("| arm | cycles | median s | bursts under 1.62 s: count, median s | bursts over 1.62 s | bursts over 1.75 s | max s | chassis C |")
    print("|---|---|---:|---|---:|---:|---:|---|")
    for arm in ("thermal_slack_rest", "minimesh_gpu_keep_warm"):
        trace = r2[arm]["trace"]
        for lo in range(0, len(trace), 50):
            seg = trace[lo:lo + 50]
            t = [r["active_s"] for r in seg]
            low = [x for x in t if x < 1.62]
            temps = [r["chassis_temp_c"] for r in seg if r["chassis_temp_c"] is not None]
            print(f"| {arm} | {lo}-{lo + len(seg) - 1} | {median(t):.3f} | {len(low)}, {median(low):.3f} | {len(t) - len(low)} | "
                  f"{sum(x > 1.75 for x in t)} | {max(t):.3f} | {min(temps)}-{max(temps)} |")
    print()


if __name__ == "__main__":
    tier1()
    tier1_compact()
    versus_published()
    keepwarm()
    levels()
    quarters()
    power()

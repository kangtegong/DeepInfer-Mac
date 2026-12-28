"""Recompute the numbers in README.md from the four JSONL files. Python 3.10+, no packages."""
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent


def load(name):
    return {(d["part"], d["capture"], d["rows"]): d for d in map(json.loads, open(HERE / name))}


def cut(d, arm, base="stock"):
    return 100 * (1 - d["median_us"][arm] / d["median_us"][base])


def compare(names, arm, keep=lambda rows: rows <= 16):
    runs = [load(n) for n in names]
    for part in ("select", "indexer"):
        keys = [k for k in runs[0] if k[0] == part and keep(k[2])]
        cuts = [[cut(r[k], arm) for k in keys] for r in runs]
        trials = [(a, b) for r in runs for k in keys for a, b in zip(r[k]["trials_us"]["stock"], r[k]["trials_us"][arm])]
        print(f"{part:8}{arm:6} median {median(cuts[0]):5.1f} / {median(cuts[1]):5.1f} %   range {min(map(min, cuts)):5.1f} to {max(map(max, cuts)):5.1f} %   "
              f"faster in both runs {sum(min(c) > 0 for c in zip(*cuts))}/{len(keys)} shapes, {sum(b < a for a, b in trials)}/{len(trials)} pairs")


def share(names):
    for name in names:
        r = load(name)
        idx = [(r["select", c, n]["median_us"], d["median_us"]) for (p, c, n), d in r.items() if p == "indexer"]
        print(f"{name}: stock selection is {median(100 * s['stock'] / i['stock'] for s, i in idx):.1f} % of the complete call, "
              f"its saving predicts {median(100 * (s['stock'] - s['split']) / i['stock'] for s, i in idx):.1f} %, "
              f"measured {median(100 * (1 - i['split'] / i['stock']) for s, i in idx):.1f} %")


def shapes(names):
    runs = [load(n) for n in names]
    print("\npart     capture             rows   keys   stock -> split, us, run 1 / run 2        peak extra bytes, stock -> split, run 1")
    for (part, capture, rows), d in runs[0].items():
        cells = " / ".join(f"{r[part, capture, rows]['median_us']['stock']:8.1f} -> {r[part, capture, rows]['median_us']['split']:8.1f}" for r in runs)
        p = d["peak_extra_bytes"]
        print(f"{part:8} {capture[10:-4]:20}{rows:3} {d['keys']:7}  {cells}   {p['stock']} -> {p['split']}")


main, extra = ("run-1.jsonl", "run-2.jsonl"), ("scan4-1.jsonl", "scan4-2.jsonl")
print("repository driver, stock and split, 19 shapes")
compare(main, "split")
share(main)
print("\nthree arms, the same 19 shapes")
compare(extra, "split")
compare(extra, "scan4")
print("\nthree arms, 32 rows only")
compare(extra, "split", lambda rows: rows == 32)
shapes(main)
rows = [d for n in main for d in load(n).values()]
print("\ntimed outputs", sum(2 * d["pairs"] for d in rows), "ordered positions", sum(1024 * d["pairs"] * d["rows"] for d in rows),
      "all equal to the captured IDs:", all(d["exact"] for d in rows))

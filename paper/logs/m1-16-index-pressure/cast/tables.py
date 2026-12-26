"""The cost of one rounding on two GPUs: python tables.py > tables.md (reads the cast-*.jsonl files here).

Each file is one run of `tools/cast_bench.py --n 1048576 --k 1024`: a Metal kernel adds k rounded products per
input value; the variants differ only in how each product is rounded."""
import json
from pathlib import Path

HERE = Path(__file__).parent
runs = {}
for f in sorted(HERE.glob("cast-*.jsonl")):
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    s = next(r for r in rows if r.get("summary"))
    runs.setdefault(s["device"], []).append((s, {r["row"]: r for r in rows if "row" in r}))
print("# The cost of one rounding on the GPU\n")
print("Printed by `tables.py` from the `cast-*.jsonl` files in this folder (December 27; `tools/cast_bench.py --n 1048576 --k 1024`, "
      "two runs per Mac, nine timed repeats each, medians). The kernel adds 1,024 products per input value; ps = picoseconds per product. "
      "The three rounded variants add their cost to the multiply-add in the first column.\n")
print("| GPU | run | multiply-add alone, ms | ps per product | + `static_cast<bfloat>`, ps | + the same rounding in three integer operations, ps | + `static_cast<half>`, ps | bfloat / half | bfloat / integer |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for dev, rs in runs.items():
    for i, (s, r) in enumerate(rs):
        per = 1e9 / (s["n"] * s["k"])  # ms -> ps per product
        add = lambda k: (r[k]["median_ms"] - r["none"]["median_ms"]) * per
        print(f"| {dev} | {i + 1} | {r['none']['median_ms']:.3f} | {r['none']['median_ms'] * per:.2f} | {add('bfloat'):.2f} | {add('int'):.2f} | {add('half'):.2f} | "
              f"{add('bfloat') / add('half'):.1f} | {add('bfloat') / add('int'):.2f} |")
print("\n| variant | output hash, by GPU and run |")
print("|---|---|")
for k in ("none", "bfloat", "int", "half"):
    print(f"| {k} | " + ", ".join(f"{dev} {i + 1}: `{r[k]['out_sha']}`" for dev, rs in runs.items() for i, (s, r) in enumerate(rs)) + " |")

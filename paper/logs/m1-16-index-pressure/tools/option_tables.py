"""Prints the tables of option_matrix.py's runs: option_tables.py <folder with run1.jsonl run2.jsonl> ..."""
import json
import sys
from pathlib import Path
from statistics import median

CALLS = ("l20_block_first", "dense_block", "prescreen_recompute", "gather_general", "gather_four", "gather_four_tail")
SETTINGS = ("neither", "unroll", "wide", "both")


def load(folder):
    head, rows = None, {}
    for path in sorted(Path(folder).glob("run*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("header"):
                head = r
            else:
                rows.setdefault((r["call"], r["setting"]), []).append(r)
    return head, rows


for folder in sys.argv[1:]:
    head, rows = load(folder)
    runs = len(next(iter(rows.values())))
    print(f"### {head['device']}, {head['memory_gib']:.0f} GiB, MLX {head['mlx']}, commit `{head['commit']}`, `{head['capture']}`, "
          f"{runs} runs of {head['reps']} trials (the second in mirrored order)\n")
    print("Median ms of each run. In brackets: against the same call with neither option.\n")
    print("| call | queries × keys | default path | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both | every output equals the default path's |")
    print("|---|---|---|---|---|---|---|---|")
    for call in CALLS:
        base = [r["median_ms"] for r in rows[(call, "neither")]]
        cells = []
        for name in ("default",) + SETTINGS:
            ms = [r["median_ms"] for r in rows[(call, name)]]
            text = " / ".join(f"{x:.2f}" for x in ms)
            if name not in ("default", "neither"):
                text += f" ({median(a / b for a, b in zip(ms, base)) - 1:+.1%})"
            cells.append(text)
        r0 = rows[(call, "neither")][0]
        same = all(r["same_as_default"] for name in ("default",) + SETTINGS for r in rows[(call, name)])
        print(f"| `{call}` | {r0['queries']} × {r0['keys']:,} | " + " | ".join(cells) + f" | {'yes' if same else 'NO'} |")
    print("\nKernels each setting built:\n")
    print("| call | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both |")
    print("|---|---|---|---|---|")
    for call in CALLS:
        built = []
        for name in SETTINGS:
            kinds = {tuple(r["built"]) for r in rows[(call, name)]}
            assert len(kinds) == 1
            built.append(", ".join(f"`{k}`" for k in kinds.pop()))
        print(f"| `{call}` | " + " | ".join(built) + " |")
    print()

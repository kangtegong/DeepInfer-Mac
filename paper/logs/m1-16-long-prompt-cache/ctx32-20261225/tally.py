"""Swap and compression by prefill peak MLX memory, for every long-prompt run (8.3K tokens and up) at cfabcb3.

Reads this folder, the 4 GiB rows in ../ctx-20261224, the wired-limit-off rows in ../wired-20261225 and the
BF16 rows through the rolling worker in ../rolling-20261225 and ../rolling34-20261225. Runs with MLX's wired
limit raised are a separate experiment and are left out.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = 2**30
FILES = (sorted(HERE.glob("*.jsonl")) + sorted((HERE.parent / "ctx-20261224").glob("*.jsonl"))
         + sorted((HERE.parent / "wired-20261225").glob("A-*.jsonl")) + sorted((HERE.parent / "rolling-20261225").glob("*.jsonl"))
         + sorted((HERE.parent / "rolling34-20261225").glob("*.jsonl")))
BINS = ((0, 10.05, "10.0 or less"), (10.05, 10.60, "10.3-10.5"), (10.60, 99, "10.8-12.0"))


def path_of(r):
    if r["kv_bits"] == 16 and not r.get("rolling"):
        return "BF16 one chunk"
    return f"{'BF16' if r['kv_bits'] == 16 else 'Q8'} worker {r.get('prefill_chunk') or 256}"


def main():
    rows = []
    for path in FILES:
        for line in path.open():
            r = json.loads(line)
            if r.get("kind") == "run" and r["prompt_tokens"] >= 8000 and not r.get("wired_limit_bytes"):
                s = r["prefill_system"]
                rows.append((r["prefill_peak_mlx_bytes"] / G, s["swapouts"], s["compressions"], r["prompt_tokens"], path_of(r), r["cache_gib"], r["correct"]))
    print(f"{len(rows)} runs, all correct: {all(r[-1] for r in rows)}")
    print("| prefill peak MLX GiB | runs | with swap-outs | with more than 1,000 compressions |")
    print("|---|---:|---:|---:|")
    for lo, hi, name in BINS:
        sel = [r for r in rows if lo <= r[0] < hi]
        print(f"| {name} | {len(sel)} | {sum(r[1] > 0 for r in sel)} | {sum(r[2] > 1000 for r in sel)} |")
    print()
    for r in sorted(rows):
        print(f"  peak {r[0]:5.2f}  tokens {r[3]:6d}  {r[4]:18s} cache {r[5]:<4g} swap-outs {r[1]:6d}  compressions {r[2]:8d}")


if __name__ == "__main__":
    main()

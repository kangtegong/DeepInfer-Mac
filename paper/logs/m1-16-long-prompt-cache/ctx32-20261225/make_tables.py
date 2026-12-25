"""Swap floor for long prompts on the M1 16 GiB: prints the tables from the raw JSONL.

Reads this folder (cache sizes other than 4 GiB, and same-session 4 GiB baselines) plus the earlier 4 GiB rows in ../ctx-20261224.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = 2**30


def runs():
    for path in sorted(HERE.glob("*.jsonl")) + sorted((HERE.parent / "ctx-20261224").glob("*.jsonl")):
        for line in path.open():
            r = json.loads(line)
            if r.get("kind") == "run":
                yield r


def main():
    rows = sorted(runs(), key=lambda r: (r["prompt_tokens"], -r["kv_bits"], r.get("prefill_chunk") or 0, r["cache_gib"]))
    print("| prompt tokens | KV | prefill chunk | cache GiB | prefill peak MLX GiB | peak minus cache GiB | swap growth by first token MB | swap-outs | compressions | first token s | decode tok/s | output |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        if r["kv_bits"] == 8 and r.get("prefill_chunk") != 2048:
            continue
        s, peak = r["prefill_system"], r["prefill_peak_mlx_bytes"] / G
        print(f"| {r['prompt_tokens']:,} | {'BF16' if r['kv_bits'] == 16 else 'Q8'} | {r.get('prefill_chunk') or 'default'} | {r['cache_gib']:g} | {peak:.2f} | "
              f"{peak - r['cache_gib']:.2f} | {max(s['swap_used_mb'], 0):.0f} | {s['swapouts']:,} | {s['compressions']:,} | {r['first_s']:.0f} | "
              f"{r['decode_tok_s']:.2f} | {'correct' if r['correct'] else 'WRONG'} |")
    print()
    for bits, chunk in ((16, None), (8, 2048)):
        pts = sorted({(r["prompt_tokens"], r["prefill_peak_mlx_bytes"] / G - r["cache_gib"]) for r in rows
                      if r["kv_bits"] == bits and r.get("prefill_chunk") == chunk})
        by = {}
        for t, v in pts:
            by.setdefault(t, []).append(v)
        xs, ys = list(by), [sum(v) / len(v) for v in by.values()]
        n, mx, my = len(xs), sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        icpt = my - slope * mx
        worst = max(abs(icpt + slope * x - y) for x, y in zip(xs, ys))
        print(f"{'BF16' if bits == 16 else 'Q8 chunk 2048'}: peak minus cache = {icpt:.2f} + {slope * 1000:.3f} GiB per 1K prompt tokens "
              f"({n} prompt lengths, worst fit error {worst:.2f} GiB)")


if __name__ == "__main__":
    main()

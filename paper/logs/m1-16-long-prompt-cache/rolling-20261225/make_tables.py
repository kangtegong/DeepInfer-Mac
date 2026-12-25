"""One 8,266-token prompt at cache 4 GiB by path and prefill chunk, and the 34,786-token rows at 3 GiB through the worker.

`Backend.generate` sends BF16 down the direct path (whole prompt in one chunk) and Q8 through the rolling worker;
`entry_mac_context.py --rolling` sends the request straight through RollingBatch, as the HTTP server does.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = 2**30
FILES = (sorted(HERE.glob("*.jsonl")) + sorted((HERE.parent / "rolling34-20261225").glob("*.jsonl"))
         + sorted((HERE.parent / "ctx-20261224").glob("*.jsonl")) + sorted((HERE.parent / "ctx32-20261225").glob("*.jsonl")))


def main():
    groups = {}
    for path in FILES:
        for line in path.open():
            r = json.loads(line)
            if r.get("kind") != "run" or (r["prompt_tokens"], r["cache_gib"]) not in ((8266, 4.0), (34786, 3.0)):
                continue
            worker = r.get("rolling") or r["kv_bits"] == 8
            chunk = (r.get("prefill_chunk") or 256) if worker else 0
            groups.setdefault((r["prompt_tokens"], chunk, -r["kv_bits"], worker), []).append(r)
    print("| prompt tokens | cache GiB | KV | path | prefill chunk | first token s | SSD read in prefill GB | prefill peak MLX GiB | decode tok/s | swap-outs in prefill | output |")
    print("|---:|---:|---|---|---|---|---:|---:|---|---|---|")
    tokens = {}
    for (n, chunk, bits, worker), rs in sorted(groups.items()):
        for r in rs:
            tokens.setdefault(n, set()).add(tuple(r["tokens"]))
        r = rs[0]
        print(f"| {n:,} | {r['cache_gib']:g} | {'BF16' if bits == -16 else 'Q8'} | {'worker' if worker else '`Backend.generate`'} | {chunk or 'whole prompt'} | "
              f"{', '.join(f'{x['first_s']:.1f}' for x in rs)} | {r['prefill_store']['bytes'] / 1e9:.1f} | {r['prefill_peak_mlx_bytes'] / G:.2f} | "
              f"{', '.join(f'{x['decode_tok_s']:.2f}' for x in rs)} | {', '.join(str(x['prefill_system']['swapouts']) for x in rs)} | "
              f"{'correct' if all(x['correct'] for x in rs) else 'WRONG'} |")
    print("\ndistinct output token sequences per prompt length:", {n: len(v) for n, v in tokens.items()})


if __name__ == "__main__":
    main()

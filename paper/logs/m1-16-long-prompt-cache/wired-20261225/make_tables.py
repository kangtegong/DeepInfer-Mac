"""MLX wired limit off/on on the M1 16 GiB: prints both tables from the JSONL next to this script.

A-*.jsonl  one 8,266-token BF16 prompt through Backend.generate (entry_mac_context.py), order off, on, on, off at 7.5 GiB, then 4 GiB
B-*.jsonl  six short prompts, 64 new tokens, expert cache 9 GiB (entry_mac_sweep.py), keep-warm off (kw0) or read (kw1),
           order kw0 off, kw0 on, kw1 off, kw1 on, kw1 on, kw1 off, kw0 on, kw0 off
"on" is mx.set_wired_limit(max_recommended_working_set_size) = 10.67 GiB before loading; "off" leaves MLX's default.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = 2**30


def records(name):
    return [json.loads(line) for line in (HERE / name).open()]


def prefill():
    print("| cache GiB | wired limit | first token s | prefill CPU user s | prefill CPU system s | prefill peak MLX GiB | swap-outs | compressions | decode tok/s | output |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for name in ("A-off.jsonl", "A-on.jsonl"):
        for r in records(name):
            if r.get("kind") != "run":
                continue
            s, c = r["prefill_system"], r["prefill_cpu_s"]
            print(f"| {r['cache_gib']:g} | {'on' if r.get('wired_limit_bytes') else 'off'} | {r['first_s']:.1f} | {c['user']:.1f} | {c['system']:.1f} | "
                  f"{r['prefill_peak_mlx_bytes'] / G:.2f} | {s['swapouts']:,} | {s['compressions']:,} | {r['decode_tok_s']:.2f} | {'correct' if r['correct'] else 'WRONG'} |")


def decode():
    print("| keep-warm | wired limit | decode tok/s, mean of 6 prompts, per invocation | peak MLX GiB |")
    print("|---|---|---|---:|")
    tokens = set()
    for kw in ("kw0", "kw1"):
        for wired in ("off", "on"):
            groups = []
            for r in records(f"B-{kw}-{wired}.jsonl"):
                if r.get("kind") == "arm":
                    groups.append([])
                elif r.get("kind") == "run":
                    groups[-1].append(r)
            tokens.add(tuple(tuple(r["tokens"]) for g in groups[:1] for r in g))
            assert all(tuple(tuple(r["tokens"]) for r in g) in tokens for g in groups)
            rates = ", ".join(f"{sum(r['decode_tok_s'] for r in g) / len(g):.2f}" for g in groups)
            peak = max(r["peak_mlx_bytes"] for g in groups for r in g) / G
            print(f"| {'off' if kw == 'kw0' else 'read'} | {wired} | {rates} | {peak:.2f} |")
    print(f"\ndistinct output token sets across the eight invocations: {len(tokens)}")


if __name__ == "__main__":
    prefill()
    print()
    decode()

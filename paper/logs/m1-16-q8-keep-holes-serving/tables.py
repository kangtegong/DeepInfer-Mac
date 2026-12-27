#!/usr/bin/env python3
"""Tables of q8_keep_holes_serving.py's runs:  python tables.py [folder with serve.jsonl and serve-long.jsonl]"""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
MB = 1e6
for name, title in (("serve.jsonl", "24 new tokens; four requests stop after 8 and are replaced by requests of 12"),
                    ("serve-long.jsonl", "128 new tokens; four requests stop after 48 and are replaced by requests of 64")):
    rows = [json.loads(l) for l in open(os.path.join(D, name)) if l.startswith("{")]
    r0 = rows[0]
    print(f"### {title}\n")
    print(f"{r0['chip']}, {r0['memory_gib']:.0f} GiB, macOS {r0['macos']}, MLX {r0['mlx']}, engine {r0['engine_sha1']}, expert cache {r0['cache_gib']:g} GiB, "
          f"Q8 KV; 16 requests at once through the HTTP app. Runs in the order shown.\n")
    print("| `DEEPINFER_Q8_KEEP_HOLES` | exchange s | tok/s | guard answers | rows leave (16 → 12): MB copied / ms | refill (12 → 16): MB copied / ms "
          "| later departures: MB copied / ms | server `contiguous_kv_copy_bytes`, MB | `peak_contiguous_kv_bytes`, MB | peak MLX GiB | swap growth MB |")
    print("|---|---:|---:|---|---|---|---|---:|---:|---:|---:|")
    for r in rows:
        b = r["rebinds"]
        leave = next(i for i, x in enumerate(b) if x["kept"] == 12 and x["arriving"] == 0)
        refill = next(i for i, x in enumerate(b) if x["kept"] == 12 and x["arriving"] == 4)
        def cell(part):
            return f"{sum(x['copied_bytes'] for x in part) / MB:.1f} / {1000 * sum(x['seconds'] for x in part):.1f}"
        print(f"| {'1' if r['keep_holes'] else 'unset'} | {r['seconds']:.1f} | {r['tok_s']:.2f} | {', '.join('yes' if g else 'no' for g in r['guard_answers'])} | "
              f"{cell(b[leave:refill])} | {cell(b[refill:refill + 1])} | {cell(b[refill + 1:])} | {r['contiguous_kv_copy_bytes'] / MB:.1f} | "
              f"{r['peak_contiguous_kv_bytes'] / MB:.1f} | {r['peak_mlx_bytes'] / 2**30:.2f} | {r['swap_used_mb'][1] - r['swap_used_mb'][0]:.0f} |")
    texts = [[(x["request"], x["text"], x["finish"]) for x in r["results"]] for r in rows]
    print(f"\nResponses: {len(texts[0])} per run, {'the same text in every run' if all(t == texts[0] for t in texts) else 'TEXTS DIFFER'}; "
          f"every one ends at its token budget: {all(r['all_length'] for r in rows)}. Rows in the wave at most {max(r['max_rows'] for r in rows)}, "
          f"refills {rows[0]['refills']}.\n")

"""DeepSeek-V4.1-Flash, real weights, layers 0-2 on the base M1: python tables.py > tables.md (reads ix*.jsonl here).

Each line of ix*.jsonl is one run of ds_index.py: a long prefill in 4,096-token chunks through this PR's engine files,
with run_flash_indexer wrapped from outside (timed per call, the returned key indices hashed)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
print("# DeepSeek-V4.1-Flash on the real weights, base M1: the index stage of the engine's own prefill\n")
print("Printed by `tables.py` from `ix*.jsonl` in this folder (December 27). Layers 0–2 of the converted checkpoint (layer 2 is the first index "
      "layer), engine files of this PR (`8b429ad`), the repository's Markdown as the prompt, 4,096-token chunks. `m1ix.sh` ran the chains; "
      "`ds_index.py` wraps `run_flash_indexer` and the scorers from outside the engine.\n")
print("| chain | run | prompt tokens | keys at the end | `DEEPINFER_DENSE_MODE` | `DEEPINFER_BLOCK_WIDE_REDUCE` | expert cache GiB | scorer launches | index calls | layer-2 index stage, s | prefill, s | experts read, GB | peak MLX GiB | swap in use | index hash | logits hash | argmax |")
print("|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|")
groups = {}
for f in sorted(HERE.glob("ix*.jsonl")):
    setup, n = {}, 0
    for line in f.read_text().splitlines():
        d = json.loads(line)
        if d["kind"] == "setup":
            setup = d
            continue
        n += 1
        ix = d["index"]["L02"]
        env = d["env"]
        calls = ", ".join(f"{k.replace('block kernel dense=1 aligned=1 ', 'block kernel ')} ×{v}" for k, v in sorted(d["scorer_calls"].items()))
        wide = env["DEEPINFER_BLOCK_WIDE_REDUCE"] or "unset"
        print(f"| `{f.stem}` | {n} | {d['tokens']:,} | {ix['keys']:,} | `{env['DEEPINFER_DENSE_MODE'] or 'auto'}` | {wide} | {setup.get('cache_gb', '')} | {calls} | {ix['calls']} | "
              f"{ix['s']:.3f} | {d['prefill_s']:.1f} | {d['ssd_gb']:.1f} | {d['peak_mlx_gib']:.2f} | {d['swap_used_mb']} | `{ix['sha']}` | `{d['logits_sha']}` | {d['argmax']} |")
        groups.setdefault(f.stem, {}).setdefault(wide, []).append((ix["s"], ix["sha"], d["logits_sha"]))
print("\n| chain | index stage, s: as is | with `DEEPINFER_BLOCK_WIDE_REDUCE=1` | change | index hashes | logits hashes |")
print("|---|---|---|---|---|---|")
for tag, g in groups.items():
    a, b = g.get("unset", []), g.get("1", [])
    if not a or not b:
        continue
    same = lambda i: "one value" if len({x[i] for x in a + b}) == 1 else "differ"
    ch = " / ".join(f"{100 * (y[0] / x[0] - 1):+.1f}%" for x, y in zip(a, b))
    print(f"| `{tag}` | {' / '.join(f'{x[0]:.2f}' for x in a)} | {' / '.join(f'{x[0]:.2f}' for x in b)} | {ch} | {same(1)} | {same(2)} |")

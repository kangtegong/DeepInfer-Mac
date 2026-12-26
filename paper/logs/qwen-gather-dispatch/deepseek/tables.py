"""Tables of the DeepSeek prefill runs: python tables.py > tables.md (reads d2.jsonl and d2b.jsonl in this folder)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
# The first pass of the last `asis` arm of d2 overlapped a four-second test of another script; it is listed and left out of the ranges.
OVERLAP = {("d2.jsonl", 7, 0)}


def runs():
    for name in ("d2.jsonl", "d2b.jsonl"):
        arm, n = None, -1
        for line in (HERE / name).read_text().splitlines():
            if not line.startswith("{"):
                continue
            r = json.loads(line)
            if r["kind"] == "setup":
                arm, n = r, n + 1
            else:
                yield name, n, arm, r


def span(xs, fmt="{:.1f}"):
    return fmt.format(min(xs)) if min(xs) == max(xs) else f"{fmt.format(min(xs))}–{fmt.format(max(xs))}"


rows = list(runs())
print("# DeepSeek-V4.1-Flash, layers 0–9, real weights: one 4,096-token prefill chunk on the M4\n")
print("Printed by `tables.py` from `d2.jsonl` and `d2b.jsonl`. `window`: every launch that would miss MLX's batched")
print("kernel is handed its slot span as a view, or its slots gathered, by a wrapper around `_slab_ffn` (`ds_prefill.py`).\n")
print("The miss column counts those launches in both modes. Engine at `cfabcb3`, unmodified; MLX 0.33.0; download of the")
print("remaining layers stopped during the runs. Engram rows are zeros, as in `scripts/decode_speed.py`, except the 2,000")
print("cached for another text, so layer 0 is the full model and later layers run without the Engram term.\n")
print("| `--cache-gb` | launches | slots per layer | pairs | pairs that miss the batched kernel as is | passes | chunk, s | tok/s | wait for the SSD, s | experts read, GB | logits (sha256, 16 hex) | argmax |")
print("|---|---|---|---:|---:|---:|---|---|---|---:|---|---:|")
for gb in (4.0, 8.0):
    for window in (False, True):
        sel = [(name, n, r) for name, n, a, r in rows if a["cache_gb"] == gb and a["window"] == window and (name, n, r["index"]) not in OVERLAP]
        rs = [r for _, _, r in sel]
        miss = {round(100 * sum(v["pairs"] for k, v in r["by_kernel"].items() if k != "batched") / r["pairs"], 1) for r in rs}
        print(f"| {gb:g} | {'window' if window else 'as is'} | {' / '.join(str(s) for s in sorted(set(rs[0]['slots']), reverse=True))} | {rs[0]['pairs']:,} | "
              f"{span(sorted(miss))} % | {len(rs)} | {span([r['prefill_s'] for r in rs])} | {span([r['tok_s'] for r in rs])} | {span([r['ssd_wait_s'] for r in rs])} | "
              f"{span([r['ssd_gb'] for r in rs])} | {', '.join(sorted({r['logits_sha'] for r in rs}))} | {', '.join(sorted({str(r['argmax']) for r in rs}))} |")
print("\n## Every pass\n")
print("| file | arm | `--cache-gb` | launches | pass | chunk, s | wait for the SSD, s | logits | note |")
print("|---|---:|---|---|---:|---:|---:|---|---|")
for name, n, a, r in rows:
    print(f"| `{name}` | {n} | {a['cache_gb']:g} | {'window' if a['window'] else 'as is'} | {r['index']} | {r['prefill_s']:.2f} | {r['ssd_wait_s']:.2f} | {r['logits_sha']} | "
          f"{'overlapped a 4 s test of another script; not in the ranges' if (name, n, r['index']) in OVERLAP else ''} |")
print("\n## By layer at 8 GiB, as is (second pass of the first arm)\n")
r = next(r for name, n, a, r in rows if a["cache_gb"] == 8.0 and not a["window"] and r["index"] == 1)
slots = {}
print("| layer | pairs | on the batched kernel | would be with its slot span | with its slots gathered | miss |")
print("|---|---:|---:|---:|---:|---:|")
for layer, d in sorted(r["pairs_by_layer"].items()):
    tot = sum(d.values())
    print(f"| {layer} | {tot:,} | {d.get('batched', 0):,} | {d.get('span', 0):,} | {d.get('distinct', 0):,} | {100 * (tot - d.get('batched', 0)) / tot:.0f} % |")
print(f"\nPairs per launch, 10th / 50th / 90th percentile: {' / '.join(str(x) for x in r['pairs_p10_50_90'])}. "
      f"Pairs of groups under 32 rows per expert, on the per-expert path: {r['per_expert_pairs']:,}.")

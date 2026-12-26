"""Tables of `chip-matrix/` (chip_matrix.py, two runs; unroll_probe.py): python chip_tables.py DIR > tables.md

DIR holds `run1.jsonl` / `run2.jsonl` (every opt-in), `fix1.jsonl` / `fix2.jsonl` (the two kernels with
DEEPINFER_SIMD_UNROLL=1), `victim.jsonl` and `probe-*.jsonl`, or any subset of them.
"""
import io
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])
CAPS = [("m3-layer2-32768.npz", "32K"), ("m4-layer2-262144.npz", "262K"), ("m4-layer2-393216.npz", "393K"),
        ("m4-layer2-524288.npz", "524K"), ("m4-layer2-393216-coherent16.npz", "393K, 16 queries")]
ARMS = {  # arm -> (switch, where it comes from)
    "scan4": ("`DEEPINFER_RADIX_SCAN4=1`", "Issue #12 #7"),
    "bands": ("`DEEPINFER_RADIX_BANDS=1`", "PR #22, base M6"),
    "queue": ("`DEEPINFER_INDEXER_QUEUE=1`", "PR #15, base M4"),
    "prescreen_gather": ("`DEEPINFER_BLOCK_PRESCREEN=1`", "PR #20, base M5"),
    "prescreen_recompute": ("`DEEPINFER_BLOCK_PRESCREEN=recompute`", "PR #20, base M5"),
    "m1_max_sum4": ("4-key head reduction, device answered `Apple M1 Max`", "PR #21, M1 Max"),
    "m1_pro_pairs": ("`DEEPINFER_M1_PRO_PAIRS=1`, device answered `Apple M1 Pro`", "PR #24, M1 Pro"),
    "m4_max_dense": ("`DEEPINFER_M4_MAX_DENSE=1`, device answered `Apple M4 Max`", "PR #26, M4 Max"),
    "m5_dense": ("`DEEPINFER_M5_DENSE=1`, device answered `Apple M5 Pro`", "PR #16, M5 Pro"),
    "m5_exact_tiles": ("`DEEPINFER_M5_EXACT_TILES=1`, device answered `Apple M5`", "PR #20, base M5"),
    "m6_mpp": ("`DEEPINFER_M6_MPP=1`, device answered `Apple M6`", "PR #25, base M6"),
}


TAKEN = {"scan4": {"radix_topk_scan4_kernel"}, "bands": {"radix_banded"}, "queue": {"queued_dense_scores"},
         "prescreen_gather": {"block_prescreen_topk_from_scores"}, "prescreen_recompute": {"block_prescreen_recompute_topk"},
         "m1_max_sum4": {"index_head_sum4_kernel"}, "m1_pro_pairs": {"tiles_in_pairs"}, "m4_max_dense": {"m4_max_dense_scores"},
         "m5_dense": {"mpp_dense_scores"}, "m5_exact_tiles": {"m5_exact_tiles"}, "m6_mpp": {"mpp_dense_scores", "m5_exact_tiles"}}


def rows(name):
    path = D / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


runs = [rows("run1.jsonl"), rows("run2.jsonl")]
headers = [r[0] for r in runs if r]


def pick(run, **want):
    return [r for r in run if all(r.get(k) == v for k, v in want.items())]


def ms(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def pair(values):
    return " / ".join("" if v is None else ms(v) for v in values)


def change(base, arm):
    return " / ".join("" if b is None or v is None else f"{(v / b - 1) * 100:+.0f}%" for b, v in zip(base, arm))


def times(slow, fast):
    return " / ".join("" if b is None or v is None else f"{b / v:.1f}×" for b, v in zip(slow, fast))


def med(run, **want):
    got = [r for r in pick(run, **want) if "error" not in r]
    return got[0]["median_ms"] if got else None


out = sys.stdout
if not headers:  # no run1 / run2 in this folder: the opt-in tables are left out
    sys.stdout = io.StringIO()
print("# Every opt-in of the index path on the base M1 (`chip-matrix/`)\n")
for h in headers:
    print(f"- run {'2 (arms mirrored)' if h['mirror'] else '1'}: {h['device']}, {h['memory_gib']:.0f} GiB, MLX {h['mlx']}, "
          f"indexer SHA-1 `{h['indexer_sha1']}`, ops SHA-1 `{h['ops_sha1']}`, {h['reps']} trials per arm, swap in use at start {h['swap_used_mb']:.0f} MB")
print("\nEvery cell is the median of 6 trials in ms, run 1 / run 2. Each arm is interleaved with the baseline named in its table, in one process.\n")

print("## Dense Top-512 (`experiments/dosa_captured_ab.py`'s `measure()`), 256 queries\n")
groups, failures = [], {}
for r in runs[0]:
    if r.get("suite") == "dense" and r["group"] not in groups:
        groups.append(r["group"])
for group in groups:
    names = []
    for r in runs[0]:
        if r.get("suite") == "dense" and r["group"] == group and r["mode"] not in names:
            names.append(r["mode"])
    base = [n for n in names if n in ("tiled", "auto")][0]
    print(f"### `{group}`: baseline `{base}`\n")
    for name in names:
        if name != base:
            print(f"- `{name}`: {ARMS[name][0]} ({ARMS[name][1]})")
    print()
    print("| capture | arm | baseline, ms | arm, ms | change | Top-512 equal to baseline and to capture | MLX peak above start, GiB: baseline → arm |")
    print("|---|---|---:|---:|---:|---|---|")
    for cap, label in CAPS:
        for name in names:
            if name == base:
                continue
            b = [med(run, suite="dense", group=group, capture=cap, mode=base) for run in runs]
            v = [med(run, suite="dense", group=group, capture=cap, mode=name) for run in runs]
            got = [x for run in runs for x in pick(run, suite="dense", group=group, capture=cap, mode=name)]
            errors = [x for x in got if "error" in x]
            if errors:
                print(f"| {label} | `{name}` | {pair(b)} | does not build here | | | |")
                failures.setdefault(name, errors[0]["error"])
                continue
            if not got:
                continue
            ok = all(x["exact_dense"] and x["exact_capture"] for x in got)
            if not all(TAKEN[name] & set(x["used"]) for x in got):
                print(f"| {label} | `{name}` | {pair(b)} | not taken at this size | | | |")
                continue
            pk_b = [x["peak_above_base_gib"] for run in runs for x in pick(run, suite="dense", group=group, capture=cap, mode=base)]
            pk_v = [x["peak_above_base_gib"] for x in got]
            print(f"| {label} | `{name}` | {pair(b)} | {pair(v)} | {change(b, v)} | {'yes' if ok else 'NO'} | {max(pk_b):.2f} → {max(pk_v):.2f} |")
    print()

if failures:
    print("Arms that do not build on this Mac:\n")
    for name, err in failures.items():
        print(f"- `{name}`: {err}")
    print()

print("## `radix_topk_sorted` alone on the finished score matrix, Top-512\n")
print("| capture | default, ms | `DEEPINFER_RADIX_SCAN4=1`, ms | change | `DEEPINFER_RADIX_BANDS=1`, ms | change | ids equal |")
print("|---|---:|---:|---:|---:|---:|---|")
for cap, label in CAPS:
    d, s, b = ([med(run, suite="radix", capture=cap, mode=m) for run in runs] for m in ("default", "scan4", "bands"))
    got = [x for run in runs for x in pick(run, suite="radix", capture=cap)]
    if got:
        ok = all(x["exact_dense"] and x["exact_capture"] for x in got)
        print(f"| {label} | {pair(d)} | {pair(s)} | {change(d, s)} | {pair(b)} | {change(d, b)} | {'yes' if ok else 'NO'} |")

print("\n## The candidate-source call (token Top-512 and 2,048 candidate blocks), 256 queries\n")
print("| capture | `tiled`, ms | `block`, ms | change | `DEEPINFER_L20_BLOCK_FIRST=1`, ms | change | tokens and blocks equal to `tiled` | MLX peak above start, GiB: tiled / block / block-first |")
print("|---|---:|---:|---:|---:|---:|---|---|")
for cap, label in CAPS:
    t, b, f = ([med(run, suite="l20", capture=cap, mode=m) for run in runs] for m in ("tiled", "block", "block_first"))
    got = [x for run in runs for x in pick(run, suite="l20", capture=cap)]
    if got:
        ok = all(x["exact_tokens"] and x["exact_blocks"] for x in got)
        took = sorted({p for x in got if x["mode"] == "block_first" for p in x["paths"]})
        peaks = " / ".join(f"{max(x['peak_above_base_gib'] for x in got if x['mode'] == m):.2f}" for m in ("tiled", "block", "block_first"))
        print(f"| {label} | {pair(t)} | {pair(b)} | {change(t, b)} | {pair(f)} | {change(t, f)} | {'yes' if ok else 'NO'} | {peaks} |"
              + ("" if took == ["['l20_block_first']"] else f" block-first took {took}"))

print("\n## 2,048 gathered candidate blocks per query (`experiments/m4_pro_gather_ab.py`'s `measure()`), device answered `Apple M4 Pro`\n")
print("| capture | queries | general scorer, ms | `DEEPINFER_M4_PRO_GATHER=1`, ms | change | scores and ids equal | kernels called |")
print("|---|---:|---:|---:|---:|---|---|")
for cap, label in CAPS:
    got = [pick(run, suite="gather", capture=cap) for run in runs]
    if any(got):
        g = [x[0] if x else None for x in got]
        if any(x and "error" in x for x in g):
            print(f"| {label} | | | does not run | | | {[x['error'][:160] for x in g if x and 'error' in x][0]} |")
            continue
        off = [x["median_ms"]["0"] if x else None for x in g]
        on = [x["median_ms"]["1"] if x else None for x in g]
        ok = all(x["exact_scores"] and x["exact_ids"] for x in g if x)
        used = sorted({k for x in g if x for k in x["used"]})
        print(f"| {label} | {[x for x in g if x][0]['queries']} | {pair(off)} | {pair(on)} | {change(off, on)} | {'yes' if ok else 'NO'} | {', '.join(used)} |")

sys.stdout = out
fix = [rows("fix1.jsonl"), rows("fix2.jsonl")]
if any(fix):
    print(("\n" if headers else "") + "# The two kernels with `DEEPINFER_SIMD_UNROLL=1` (`fix1.jsonl`, `fix2.jsonl`: the patched indexer of this change)\n")
    for h in [f[0] for f in fix if f]:
        print(f"- run {'2 (arms mirrored)' if h['mirror'] else '1'}: {h['device']}, {h['memory_gib']:.0f} GiB, MLX {h['mlx']}, indexer SHA-1 `{h['indexer_sha1']}`, "
              f"{h['reps']} trials per arm ({h['gather_reps']} in the gathered call), swap in use at start {h['swap_used_mb']:.0f} MB")
    L20 = ("tiled", "block", "block_wide", "block_first", "block_first_unrolled", "block_first_unrolled_wide")
    print("\n## The candidate-source call (token Top-512 and 2,048 candidate blocks), 256 queries, ms\n")
    print("| capture | `tiled` | `block` | `block` + wide reduce | block-first | block-first + unroll | block-first + unroll + wide reduce | "
          "unrolled against as is | unrolled against `tiled` | tokens and blocks equal to `tiled` |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for cap, label in CAPS:
        got = [x for run in fix for x in pick(run, suite="l20", capture=cap)]
        if not got:
            continue
        m = {name: [med(run, suite="l20", capture=cap, mode=name) for run in fix] for name in L20}
        took = sorted({p for x in got if x["mode"].startswith("block_first") for p in x["paths"]})
        ok = all(x["exact_tokens"] and x["exact_blocks"] for x in got)
        if took != ["['l20_block_first']"]:
            print(f"| {label} | {pair(m['tiled'])} | {pair(m['block'])} | {pair(m['block_wide'])} | not taken at this size | | | | | {'yes' if ok else 'NO'} |")
            continue
        speed = times(m["block_first"], m["block_first_unrolled"])
        print(f"| {label} | " + " | ".join(pair(m[name]) for name in L20) + f" | {speed} | {change(m['tiled'], m['block_first_unrolled'])} | {'yes' if ok else 'NO'} |")
    print("\nMLX peak above the start of the call, GiB (largest over both runs):\n")
    print("| capture | `tiled` | `block` | block-first | block-first + unroll |")
    print("|---|---:|---:|---:|---:|")
    for cap, label in CAPS:
        got = [x for run in fix for x in pick(run, suite="l20", capture=cap)]
        if got:
            print(f"| {label} | " + " | ".join(f"{max(x['peak_above_base_gib'] for x in got if x['mode'] == name):.2f}"
                                               for name in ("tiled", "block", "block_first", "block_first_unrolled")) + " |")
    G = ("general", "general_wide", "four_blocks", "four_blocks_unrolled")
    print("\n## 2,048 gathered candidate blocks per query (`score_candidate_blocks_topk`), device answered `Apple M4 Pro` for PR #27's kernel, ms\n")
    print("| capture | queries | general scorer | general + wide reduce | PR #27's kernel | PR #27's kernel + unroll | unrolled against as is | "
          "unrolled against general | score bits and ids equal |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for cap, label in CAPS:
        got = [x for run in fix for x in pick(run, suite="gather3", capture=cap)]
        if not got:
            continue
        m = {name: [med(run, suite="gather3", capture=cap, mode=name) for run in fix] for name in G}
        ok = all(x["exact_scores"] and x["exact_ids"] for x in got)
        speed = times(m["four_blocks"], m["four_blocks_unrolled"])
        print(f"| {label} | {got[0]['queries']} | " + " | ".join(pair(m[name]) for name in G)
              + f" | {speed} | {change(m['general'], m['four_blocks_unrolled'])} | {'yes' if ok else 'NO'} |")

rec = [rows("recompute1.jsonl"), rows("recompute2.jsonl")]
if any(rec):
    print("\n# PR #20's `recompute` with `DEEPINFER_BLOCK_WIDE_REDUCE=1` in its two kernels (`recompute1.jsonl`, `recompute2.jsonl`)\n")
    for h in [f[0] for f in rec if f]:
        print(f"- run {'2 (arms mirrored)' if h['mirror'] else '1'}: {h['device']}, {h['memory_gib']:.0f} GiB, MLX {h['mlx']}, indexer SHA-1 `{h['indexer_sha1']}`, "
              f"{h['reps']} trials per arm, swap in use at start {h['swap_used_mb']:.0f} MB")
    R = ("tiled", "block", "block_wide", "prescreen_recompute", "prescreen_recompute_wide")
    print("\n## Dense Top-512 (`experiments/dosa_captured_ab.py`'s `measure()`), ms\n")
    print("| capture | `tiled` | `block` | `block` + option | `recompute` | `recompute` + option | option in `recompute` | `recompute` against `tiled`: as is → option | "
          "Top-512 equal to `tiled` and to capture | paths |")
    print("|---|---:|---:|---:|---:|---:|---:|---|---|---|")
    for cap, label in CAPS:
        got = [x for run in rec for x in pick(run, suite="dense", group="recompute", capture=cap) if "error" not in x]
        if not got:
            continue
        m = {name: [med(run, suite="dense", group="recompute", capture=cap, mode=name) for run in rec] for name in R}
        ok = all(x["exact_dense"] and x["exact_capture"] for x in got)
        paths = sorted({p for x in got if x["mode"].startswith("prescreen") for p in x["paths"]})
        print(f"| {label} | " + " | ".join(pair(m[name]) for name in R) + f" | {change(m['prescreen_recompute'], m['prescreen_recompute_wide'])} | "
              f"{change(m['tiled'], m['prescreen_recompute'])} → {change(m['tiled'], m['prescreen_recompute_wide'])} | {'yes' if ok else 'NO'} | {', '.join(paths)} |")
    print("\nMLX peak above the start of the call, GiB (largest over both runs):\n")
    print("| capture | `tiled` | `block` | `recompute` | `recompute` + option |")
    print("|---|---:|---:|---:|---:|")
    for cap, label in CAPS:
        got = [x for run in rec for x in pick(run, suite="dense", group="recompute", capture=cap) if "error" not in x]
        if got:
            print(f"| {label} | " + " | ".join(f"{max(x['peak_above_base_gib'] for x in got if x['mode'] == name):.2f}"
                                               for name in ("tiled", "block", "prescreen_recompute", "prescreen_recompute_wide")) + " |")

for name, title in (("stages-262144.jsonl", "262K"), ("stages-393216.jsonl", "393K"), ("stages-524288.jsonl", "524K")):
    st = rows(name)
    if not st:
        continue
    h = st[0]
    print(f"\n## The steps of `recompute` (`recompute_stages.py`), {title} capture: {h['queries']} queries, {h['keys']:,} keys, "
          f"{h['blocks32']:,} blocks of 32, {h['reps']} trials, indexer SHA-1 `{h['indexer_sha1']}`\n")
    print("| row | median, ms | range, ms | bits equal to |")
    print("|---|---:|---:|---|")
    for r in st[1:]:
        eq = f"`{r['bits_equal'][0]}`: {'yes' if r['bits_equal'][1] else 'NO'}" if "bits_equal" in r else ""
        print(f"| `{r['row']}` | {ms(r['median_ms'])} | {ms(r['min_ms'])}–{ms(r['max_ms'])} | {eq} |")
    by = {r["row"]: r["median_ms"] for r in st[1:]}
    total = by["maxima"] + by["select_blocks"] + by["refine"] + by["select_keys"]
    print(f"\nThe four steps add up to {ms(total)} ms (`recompute`: {ms(by['recompute'])}). Of the first pass, "
          f"the head reduction is {(1 - by['maxima_no_reduction'] / by['maxima']) * 100:.0f}% and its two roundings per head "
          f"{(1 - by['maxima_no_rounding'] / by['maxima']) * 100:.0f}%.")

victim = rows("victim.jsonl")
if victim:
    print("\n## `experiments/qwen_victim_sort_replay.py --slots 202 1618 3236` (Issue #12 #14, on by default), CPU\n")
    print("| slots | timed calls | naive, ms | cached, ms | speedup, round 1 / round 2 | exact |")
    print("|---:|---:|---:|---:|---:|---|")
    for r in victim:
        a, b = r["round1_ms"], r["round2_ms"]
        print(f"| {r['slots']} | {r['timed_calls']} | {a['naive']:.0f} / {b['naive']:.0f} | {a['cached']:.0f} / {b['cached']:.0f} | "
              f"{a['speedup']:.2f}× / {b['speedup']:.2f}× | {'yes' if r['exact_match'] else 'NO'} |")

for name, title in (("probe-262k.jsonl", "262K"), ("probe-524k.jsonl", "524K"), ("probe-32k.jsonl", "32K")):
    probe = rows(name)
    if not probe:
        continue
    h = probe[0]
    print(f"\n## The loops over the 16 accumulators (`unroll_probe.py`), {title} capture: {h['queries']} queries, {h['keys']:,} keys, "
          f"{h['candidate_blocks']} candidate blocks, {h['reps']} trials\n")
    print("| kernel | median, ms | range, ms | bits equal to |")
    print("|---|---:|---:|---|")
    for r in probe[1:]:
        eq = f"`{r['bits_equal'][0]}`: {'yes' if r['bits_equal'][1] else 'no'}" if "bits_equal" in r else ""
        print(f"| `{r['row']}` | {ms(r['median_ms'])} | {ms(r['min_ms'])}–{ms(r['max_ms'])} | {eq} |")

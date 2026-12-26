"""Where PR #20's `recompute` spends its time on this GPU, and what DEEPINFER_BLOCK_WIDE_REDUCE=1 changes in it.

    python recompute_stages.py REPO [--overlay DIR] [--capture m4-layer2-262144.npz] [--reps 12]

REPO is a checkout whose `recompute` kernels take the option, or `--overlay` holds such a `deepinfer_mac` package.
`block_prescreen_recompute_topk` is four steps: a pass over every key that keeps the maximum of each 32-key block,
a Top-512 of those maxima, an exact recompute of the 528 blocks kept (16,896 keys per query), and a Top-512 of those.
On one captured DeepSeek index input this times, interleaved:

- `maxima`, `maxima_wide`: the first pass without and with the option;
- `maxima_no_rounding`, `maxima_no_reduction`: timing-only variants of the unmodified pass (its head reduction without
  the two BF16 roundings per head; no head reduction);
- `select_blocks`: Top-512 of the maxima; `refine`, `refine_wide`: the recompute; `select_keys`: Top-512 of its output;
- `block`, `block_wide`: `_dense_block_scores` without and with the option, and `tiles`: `_dense_slc_scores`, for scale;
- `recompute`, `recompute_wide`: the whole call, and `tiled_top512`: `_dense_slc_scores` then `radix_topk_sorted`.

`bits_equal` compares two rows' outputs bit for bit. Prints one JSON line per row. Run from the repo's virtualenv.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("repo")
p.add_argument("--capture", default="m4-layer2-262144.npz")
p.add_argument("--reps", type=int, default=12)
p.add_argument("--overlay", type=Path, help="a directory whose deepinfer_mac package (with the option) is used instead of REPO's")
a = p.parse_args()
repo = Path(a.repo).resolve()
sys.path[:0] = [str(repo), str(repo / "experiments")]
if a.overlay:
    sys.path.insert(0, str(a.overlay.resolve()))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from deepinfer_mac.model import flash_indexer_mlx as flash  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402

text = Path(flash.__file__).read_text()
SRC = re.search(r'def _score_max32_blocks_kernel\(aligned=False, wide=False\):\n    """.*?"""\n    src = """(.*?)"""', text, re.S).group(1)
ROUND = re.compile(r"float d_bf = static_cast<float>\(static_cast<bfloat>\(dots_sh\[sg\]\[h \* 8 \+ lane\]\)\);\s*"
                   r"sum_acc \+= static_cast<float>\(static_cast<bfloat>\(max\(d_bf, 0\.0f\) \* w_sh\[h\]\)\);")
LOOP = re.compile(r"for \(int h = 0; h < 32; h\+\+\) \{.*?\n\s*\}\n", re.S)
assert len(ROUND.findall(SRC)) == 1 and len(LOOP.findall(SRC)) == 1 and SRC.count("simdgroup_multiply_accumulate") == 8

with TemporaryDirectory(prefix="deepinfer-recompute-") as directory:
    unpack(DEFAULT, Path(directory))
    with np.load(Path(directory) / a.capture, allow_pickle=False) as raw:
        q, w, k = [mx.array(raw[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        vis = mx.array(raw["visible"], mx.int32)
    mx.eval(q, w, k, vis)
rows, n = len(q), len(k)
nb, aligned = (n + 31) // 32, n % 8 == 0
groups = (nb + 31) // 32
assert n > 16896, "recompute scores densely at this size"


def maxima_kernel(kern):
    return lambda: kern(inputs=[q, w, k, vis], grid=(groups * rows * 128, 1, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(rows, nb)], output_dtypes=[mx.bfloat16])[0]


def variant(name, source):
    return maxima_kernel(mx.fast.metal_kernel(name=f"recompute_{name}", input_names=["q", "w", "k", "visible"], output_names=["maxima"],
                                              header=f"#define ALIGNED {int(aligned)}\n#define WIDE 0\n" + flash._METAL_HEADER, source=source))


maxima = maxima_kernel(flash._score_max32_blocks_kernel(aligned=aligned, wide=False))
kept_maxima = maxima()
ids = flash.radix_topk_sorted(kept_maxima, mx.full((rows,), nb, mx.int32), 512)
mx.eval(kept_maxima, ids)


def refine(wide):
    kern = flash._refine_prescreen_32_kernel(aligned=aligned, wide=wide)
    return lambda: kern(inputs=[q, w, k, vis, ids], grid=(528 * 128, rows, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(rows, 16896)], output_dtypes=[mx.bfloat16])[0]


kept_small = refine(False)()
mx.eval(kept_small)


def with_option(on, fn):
    def run():
        os.environ["DEEPINFER_BLOCK_WIDE_REDUCE"] = "1" if on else "0"
        return fn()
    return run


runs = {
    "maxima": maxima,
    "maxima_wide": maxima_kernel(flash._score_max32_blocks_kernel(aligned=aligned, wide=True)),
    "maxima_no_rounding": variant("no_rounding", ROUND.sub("sum_acc += max(dots_sh[sg][h * 8 + lane], 0.0f) * w_sh[h];", SRC)),
    "maxima_no_reduction": variant("no_reduction", LOOP.sub("sum_acc = dots_sh[sg][lane];\n", SRC)),
    "select_blocks": lambda: flash.radix_topk_sorted(kept_maxima, mx.full((rows,), nb, mx.int32), 512),
    "refine": refine(False),
    "refine_wide": refine(True),
    "select_keys": lambda: flash.radix_topk_sorted(kept_small, mx.full((rows,), 16896, mx.int32), 512),
    "block": with_option(False, lambda: flash._dense_block_scores(q, w, k, vis)),
    "block_wide": with_option(True, lambda: flash._dense_block_scores(q, w, k, vis)),
    "tiles": lambda: flash._dense_slc_scores(q, w, k),
    "recompute": with_option(False, lambda: flash.block_prescreen_recompute_topk(q, w, vis, k, 512)),
    "recompute_wide": with_option(True, lambda: flash.block_prescreen_recompute_topk(q, w, vis, k, 512)),
    "tiled_top512": lambda: flash.radix_topk_sorted(flash._dense_slc_scores(q, w, k), vis, 512, pad_to=512),
}
REFERENCE = {"maxima_wide": "maxima", "refine_wide": "refine", "block_wide": "block", "recompute_wide": "recompute",
             "recompute": "tiled_top512"}
times = {name: [] for name in runs}
order = list(runs)
for rep in range(-1, a.reps):
    for name in (order if rep % 2 else order[::-1]):
        t0 = time.perf_counter()
        out = runs[name]()
        mx.eval(out)
        dt = (time.perf_counter() - t0) * 1e3
        if rep >= 0:
            times[name].append(dt)
        del out
print(json.dumps({"header": True, "capture": a.capture, "queries": rows, "keys": n, "blocks32": nb, "reps": a.reps,
                  "device": mx.device_info().get("device_name"), "mlx": mx.__version__,
                  "indexer_sha1": hashlib.sha1(Path(flash.__file__).read_bytes()).hexdigest()[:12]}), flush=True)
for name in order:
    row = {"row": name, "median_ms": round(median(times[name]), 2), "min_ms": round(min(times[name]), 2), "max_ms": round(max(times[name]), 2)}
    if name in REFERENCE:
        got, ref = runs[name](), runs[REFERENCE[name]]()
        same = got.dtype == ref.dtype and got.shape == ref.shape
        if same:
            same = mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item() if got.dtype == mx.bfloat16 else mx.array_equal(got, ref).item()
        row["bits_equal"] = REFERENCE[name], bool(same)
    row["trials_ms"] = [round(x, 2) for x in times[name]]
    print(json.dumps(row), flush=True)

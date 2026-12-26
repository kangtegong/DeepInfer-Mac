"""Why two exact kernels of the index path are slow on this GPU: their loops over a 4x4 array of SIMD-group matrices.

    python unroll_probe.py REPO [--capture m4-layer2-262144.npz] [--reps 6]

`_l20_block_scores_kernel` (DEEPINFER_L20_BLOCK_FIRST=1) and `_gather_four_blocks_kernel` (PR #27) hold 16 `simdgroup_float8x8`
accumulators in an array and walk it with plain `for` loops. `_m4_max_dense_kernel` (PR #26) has the same 16 accumulators and
marks those loops `#pragma clang loop unroll(full)`. On one captured DeepSeek index input this times, interleaved:

- `l20_scores`: the L20 block-maxima kernel as in the repo; `l20_scores_unrolled`: its source with that pragma on every
  loop of four; `l20_scores_d2`: with the pragma and `unroll_count(2)` on the 16-step loop as well (PR #26's full set);
- `four_blocks`: PR #27's gathered scorer as in the repo; `four_blocks_unrolled`, `four_blocks_d2`: the same edits;
- `general_gather`: the general gathered scorer (`_score_blocks_kernel`), which holds 4 accumulators by name;
- `m4_max_dense`: PR #26's scorer, `block`: `_dense_block_scores`, `tiles`: `_dense_slc_scores`, for scale.

`bits_equal` compares each edited kernel's output with the repo kernel's, bit for bit. Prints one JSON line per row.
Run from the repo's virtualenv.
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
p.add_argument("--reps", type=int, default=6)
p.add_argument("--skip", action="append", default=[])
a = p.parse_args()
repo = Path(a.repo).resolve()
sys.path[:0] = [str(repo), str(repo / "experiments")]
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from deepinfer_mac.model import flash_indexer_mlx as flash  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402

text = Path(flash.__file__).read_text()
L20 = re.search(r'def _l20_block_scores_kernel\(\):\n    """.*?"""\n    src = """(.*?)"""', text, re.S).group(1)
FOUR = re.search(r'def _gather_four_blocks_kernel\(\):.*?source="""(.*?)""",', text, re.S).group(1)
FOUR_LOOP = re.compile(r"^(\s*)(for \((?:int|uint) (\w) = 0; \3 < 4; (?:\+\+\3|\3\+\+)\))", re.M)
D_LOOP = re.compile(r"^(\s*)(for \((?:int|uint) d = 0; d < 128; d \+= 8\))", re.M)
assert len(FOUR_LOOP.findall(L20)) == 7 and len(FOUR_LOOP.findall(FOUR)) == 8, (len(FOUR_LOOP.findall(L20)), len(FOUR_LOOP.findall(FOUR)))
assert len(D_LOOP.findall(L20)) == 1 and len(D_LOOP.findall(FOUR)) == 1


def unrolled(src, d2=False):
    src = FOUR_LOOP.sub(r"\1#pragma clang loop unroll(full)\n\1\2", src)
    return D_LOOP.sub(r"\1#pragma clang loop unroll_count(2)\n\1\2", src) if d2 else src


with TemporaryDirectory(prefix="deepinfer-unroll-") as directory:
    unpack(DEFAULT, Path(directory))
    with np.load(Path(directory) / a.capture, allow_pickle=False) as raw:
        q, w, k = [mx.array(raw[name]).view(mx.bfloat16) for name in ("q", "w", "keys")]
        vis = mx.array(raw["visible"], mx.int32)
    mx.eval(q, w, k, vis)
rows, n = len(q), len(k)
nb = n // 8
dense = flash._dense_block_scores(q, w, k, vis)
cand = flash.select_candidate_block_ids(dense, vis, 2048)
mx.eval(cand)
del dense


def l20(src, name):
    kern = mx.fast.metal_kernel(name=name, input_names=["q", "w", "keys", "visible"], output_names=["out"],
                                header=flash._METAL_HEADER, source=src)
    return lambda: kern(inputs=[q, w, k, vis], grid=(((rows + 3) // 4) * 128, nb // 4, 1), threadgroup=(128, 1, 1),
                        output_shapes=[(rows, nb)], output_dtypes=[mx.bfloat16])[0]


def four(src, name):
    kern = mx.fast.metal_kernel(name=name, input_names=["q", "w", "k", "blocks", "visible"], output_names=["out"],
                                header=flash._METAL_HEADER, source=src)
    width = cand.shape[1] * 8
    return lambda: kern(inputs=[q, w, k, cand, vis], grid=(width, rows, 1), threadgroup=(32, 1, 1),
                        output_shapes=[(rows, width)], output_dtypes=[mx.bfloat16])[0]


def general_gather():
    os.environ["DEEPINFER_M4_PRO_GATHER"] = "0"
    return flash._gathered_scores(q, w, k, cand, vis)


runs = {
    "l20_scores": l20(L20, "probe_l20"),
    "l20_scores_unrolled": l20(unrolled(L20), "probe_l20_unrolled"),
    "l20_scores_d2": l20(unrolled(L20, d2=True), "probe_l20_d2"),
    "four_blocks": four(FOUR, "probe_four"),
    "four_blocks_unrolled": four(unrolled(FOUR), "probe_four_unrolled"),
    "four_blocks_d2": four(unrolled(FOUR, d2=True), "probe_four_d2"),
    "general_gather": general_gather,
    "block": lambda: flash._dense_block_scores(q, w, k, vis),
    "tiles": lambda: flash._dense_slc_scores(q, w, k),
}
if rows % 4 == 0 and n % 32 == 0:
    runs["m4_max_dense"] = lambda: flash._m4_max_dense_scores(q, w, k, vis)
for name in a.skip:
    runs.pop(name)
REFERENCE = {"l20_scores_unrolled": "l20_scores", "l20_scores_d2": "l20_scores", "four_blocks_unrolled": "four_blocks",
             "four_blocks_d2": "four_blocks", "general_gather": "four_blocks", "m4_max_dense": "block"}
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
print(json.dumps({"header": True, "capture": a.capture, "queries": rows, "keys": n, "candidate_blocks": cand.shape[1],
                  "device": mx.device_info().get("device_name"), "mlx": mx.__version__, "reps": a.reps,
                  "indexer_sha1": hashlib.sha1(Path(flash.__file__).read_bytes()).hexdigest()[:12]}), flush=True)
for name in order:
    row = {"row": name, "median_ms": round(median(times[name]), 2), "min_ms": round(min(times[name]), 2), "max_ms": round(max(times[name]), 2)}
    if name in REFERENCE and REFERENCE[name] in runs:
        got, ref = runs[name](), runs[REFERENCE[name]]()
        row["bits_equal"] = REFERENCE[name], bool(got.dtype == ref.dtype and got.shape == ref.shape
                                                  and mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())
    row["trials_ms"] = [round(x, 2) for x in times[name]]
    print(json.dumps(row), flush=True)

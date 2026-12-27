"""DEEPINFER_SIMD_UNROLL and DEEPINFER_BLOCK_WIDE_REDUCE, each alone and both, on one Mac. No model weights.

    python option_matrix.py REPO [--capture m4-layer2-262144.npz] [--reps 6] [--mirror]

REPO is a checkout that has both options. On the repo's captured layer-2 index input it times six calls, each under
the four settings of the two options, interleaved in one process, after the default path of that call:

- `l20_block_first`: the candidate-source call (token Top-512 and 2,048 candidate blocks) with DEEPINFER_L20_BLOCK_FIRST=1;
  default path: `tiled`.
- `dense_block`: the same call with DEEPINFER_DENSE_MODE=block; default path: `tiled`.
- `prescreen_recompute`: an index layer with DEEPINFER_BLOCK_PRESCREEN=recompute (PR #20); default path: `tiled`.
- `gather_general`: the candidate consumer through the general gathered scorer, 256 queries; it is the default path itself.
- `gather_four`: the consumer through the four-block kernel, 256 queries (DEEPINFER_M4_PRO_GATHER=1); default path: the
  general scorer.
- `gather_four_tail`: the consumer through the four-block kernel with a 5-key final block, 8 queries, keys cut to
  262,141 (DEEPINFER_M4_GATHER=1, the dispatch of #44); default path: the general scorer.

The engine enables the four-block kernel for one chip by `mx.device_info()["device_name"]`; for those two calls this
script answers that check with the chip's name (`device` in the row). A row per call and setting: median / min / max ms,
`same_as_default` (token IDs, and candidate blocks or score bits, equal to the default path's), and `built`, the kernel
variants the setting built. Prints JSON lines.
"""
import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("repo", type=Path)
p.add_argument("--capture", default="m4-layer2-262144.npz")
p.add_argument("--reps", type=int, default=6)
p.add_argument("--mirror", action="store_true", help="the four settings in reverse order")
p.add_argument("--commit", default="", help="the commit of REPO when it is an export without .git")
a = p.parse_args()
a.repo = a.repo.resolve()
sys.path[:0] = [str(a.repo), str(a.repo / "experiments")]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import deepinfer_mac  # noqa: E402
from deepinfer_mac.model import flash_indexer_mlx as ix  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402

assert Path(deepinfer_mac.__file__).resolve().parent.parent == a.repo
DEV = "OPTION_MATRIX_DEVICE"
UNROLL, WIDE = "DEEPINFER_SIMD_UNROLL", "DEEPINFER_BLOCK_WIDE_REDUCE"
MANAGED = (UNROLL, WIDE, DEV, "DEEPINFER_DOSA_PP", "DEEPINFER_DOSA_MIN_KEYS", "DEEPINFER_DENSE_MODE", "DEEPINFER_L20_BLOCK_FIRST",
           "DEEPINFER_M4_GATHER", "DEEPINFER_M4_PRO_GATHER", "DEEPINFER_BLOCK_PRESCREEN", "DEEPINFER_INDEXER_QUEUE",
           "DEEPINFER_RADIX_BANDS", "DEEPINFER_RADIX_SCAN4", "DEEPINFER_M4_MAX_DENSE", "DEEPINFER_M2_MAX_DENSE")
BASE = {"DEEPINFER_DOSA_PP": "0", "DEEPINFER_DOSA_MIN_KEYS": str(1 << 30)}
SETTINGS = {"neither": {}, "unroll": {UNROLL: "1"}, "wide": {WIDE: "1"}, "both": {UNROLL: "1", WIDE: "1"}}

real_device_info = mx.device_info
mx.device_info = lambda: dict(real_device_info(), device_name=os.environ[DEV]) if os.environ.get(DEV) else real_device_info()
built = collections.Counter()


def count(name, label):
    inner = getattr(ix, name)

    def outer(*args, **kwargs):
        built[label(*args, **kwargs)] += 1
        return inner(*args, **kwargs)

    setattr(ix, name, outer)


count("_l20_block_scores_kernel", lambda unroll=False: "l20_block_scores" + "+unroll" * bool(unroll))
count("_gather_four_blocks_kernel", lambda partial=False, unroll=False: "gather_four_blocks" + "+tail" * bool(partial) + "+unroll" * bool(unroll))
count("_score_blocks_kernel", lambda *args, wide=False, **kw: "score_blocks" + "+wide" * bool(wide))
count("_score_max32_blocks_kernel", lambda *args, wide=False, **kw: "score_max32_blocks" + "+wide" * bool(wide))
count("_refine_prescreen_32_kernel", lambda *args, wide=False, **kw: "refine_prescreen_32" + "+wide" * bool(wide))


def set_env(env):
    for key in MANAGED:
        os.environ.pop(key, None)
    os.environ.update(BASE)
    os.environ.update(env)


def emit(**row):
    print(json.dumps(row), flush=True)


def equal(x, y) -> bool:
    return all(bool(mx.array_equal(u, v).item()) for u, v in zip(x, y))


def run_call(call, fn, default_env, env, **meta):
    """fn() -> tuple of arrays. The default path once for reference and timing, then the four settings interleaved."""
    names = list(SETTINGS)[::-1] if a.mirror else list(SETTINGS)
    arms = {"default": default_env, **{n: dict(env, **SETTINGS[n]) for n in names}}
    ms, same, kernels = {n: [] for n in arms}, {n: True for n in arms}, {}
    reference = None
    for rep in range(-1, a.reps):
        order = list(arms) if rep < 0 else (["default"] + names if rep % 2 == 0 else names[::-1] + ["default"])
        for name in order:
            set_env(arms[name])
            built.clear()
            start = perf_counter()
            out = fn()
            mx.eval(*out)
            elapsed = (perf_counter() - start) * 1000
            if reference is None:
                reference = out
            same[name] &= equal(out, reference)
            if rep >= 0:
                ms[name].append(elapsed)
            kernels.setdefault(name, sorted(built))
            del out
    for name in arms:
        emit(call=call, setting=name, unroll=arms[name].get(UNROLL) == "1", wide=arms[name].get(WIDE) == "1",
             device=arms[name].get(DEV), same_as_default=same[name], built=kernels[name], median_ms=round(median(ms[name]), 3),
             min_ms=round(min(ms[name]), 3), max_ms=round(max(ms[name]), 3), trials_ms=[round(x, 3) for x in ms[name]], **meta)
    mx.clear_cache()


def main(path):
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(raw["visible"], mx.int32)
        truth = mx.array(raw["topk"], mx.int32)
    mx.eval(q, w, keys, visible, truth)
    cfg = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128, candidate_block_size=8, candidate_topk_blocks=2048)
    source = SimpleNamespace(a=cfg, uses_candidates=False, is_candidate_source=True)

    def candidate_source():
        shared = SimpleNamespace()
        ids = ix.run_flash_indexer(source, q, w, visible, keys, len(keys), shared)
        return ids, shared.candidate_blocks

    tiled = {"DEEPINFER_DENSE_MODE": "tiled"}
    meta = dict(queries=len(q), keys=len(keys))
    run_call("l20_block_first", candidate_source, tiled, {"DEEPINFER_DENSE_MODE": "auto", "DEEPINFER_L20_BLOCK_FIRST": "1"}, **meta)
    run_call("dense_block", candidate_source, tiled, {"DEEPINFER_DENSE_MODE": "block"}, **meta)
    layer = SimpleNamespace(a=cfg, uses_candidates=False, is_candidate_source=False)
    run_call("prescreen_recompute", lambda: (ix.run_flash_indexer(layer, q, w, visible, keys, len(keys), SimpleNamespace()),),
             tiled, {"DEEPINFER_DENSE_MODE": "tiled", "DEEPINFER_BLOCK_PRESCREEN": "recompute"}, **meta)

    set_env({})
    dense = ix._dense_block_scores(q, w, keys, visible)
    blocks = ix.select_candidate_block_ids(dense, visible, 2048)
    mx.eval(blocks)
    del dense

    def consumer(q, w, keys, blocks, visible):
        return lambda: (ix.score_candidate_blocks_topk(q, w, keys, blocks, visible, 512),
                        ix._gathered_scores(q, w, keys, blocks, visible).view(mx.uint16))

    whole = consumer(q, w, keys, blocks, visible)
    run_call("gather_general", whole, {}, {}, **meta)
    run_call("gather_four", whole, {}, {"DEEPINFER_M4_PRO_GATHER": "1", DEV: "Apple M4 Pro"}, **meta)

    rows, drop = 8, 3
    q8, w8, cut = q[-rows:], w[-rows:], keys[:len(keys) - drop]
    vis8 = mx.minimum(visible[-rows:], len(cut))
    set_env({})
    dense = ix._dense_block_scores(q8, w8, cut, vis8)
    blocks8 = ix.select_candidate_block_ids(dense, vis8, 2048)
    mx.eval(blocks8)
    del dense
    assert bool(mx.any(blocks8 == (len(cut) - 1) // 8).item()), "the final block is not a candidate"
    run_call("gather_four_tail", consumer(q8, w8, cut, blocks8, vis8), {}, {"DEEPINFER_M4_GATHER": "1", DEV: "Apple M4"},
             queries=rows, keys=len(cut), tail_keys=len(cut) % 8)


mx.set_cache_limit(512 << 20)
info = real_device_info()
git = lambda *args: subprocess.run(["git", "-C", str(a.repo), *args], capture_output=True, text=True).stdout.strip()
swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).split("used =")[1].split("M")[0].strip()
emit(header=True, device=info.get("device_name"), memory_gib=info["memory_size"] / 2**30, mlx=mx.__version__, capture=a.capture,
     reps=a.reps, mirror=a.mirror, swap_used_mb=float(swap), commit=a.commit or git("rev-parse", "--short", "HEAD"),
     indexer_sha1=hashlib.sha1(Path(ix.__file__).read_bytes()).hexdigest()[:12])
with TemporaryDirectory(prefix="deepinfer-index-") as directory:
    unpack(DEFAULT, Path(directory))
    main(Path(directory) / a.capture)

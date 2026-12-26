"""Every opt-in of the DeepSeek index path at `cfabcb3` on one Mac, on the repo's captured layer-2 index inputs.

    python chip_matrix.py REPO [--suite dense --suite radix --suite l20 --suite gather --suite gather3]
                               [--group NAME] [--reps 6] [--mirror] [--overlay DIR]

No model weights. Each arm is interleaved with its baseline in one process and checked for exactness:

- `dense`: `experiments/dosa_captured_ab.py`'s `measure()` (256 queries, Top-512), in groups of a baseline and the
  arms compared with it: `selection` (DEEPINFER_RADIX_SCAN4, DEEPINFER_RADIX_BANDS), `queue` (DEEPINFER_INDEXER_QUEUE),
  `prescreen` (DEEPINFER_BLOCK_PRESCREEN=1|recompute), `m1_family` (PR #21's 4-key head reduction, PR #24's pair-wise
  tiles) and `other_chips` (PR #26's M4 Max scorer, PR #16's M5 dense scorer, PR #20's M5 exact tiles, PR #25's M6 dispatch);
- `radix`: `radix_topk_sorted` alone on the finished score matrix, default / scan4 / bands;
- `l20`: the candidate-source call (token Top-512 plus 2,048 candidate blocks) as `tiled`, `block` and
  DEEPINFER_L20_BLOCK_FIRST=1;
- `gather`: `experiments/m4_pro_gather_ab.py`'s `measure()` (PR #27's 4-block gathered scorer against the general one).

With `--overlay DIR`, a directory holding a `deepinfer_mac` package that has DEEPINFER_SIMD_UNROLL and
DEEPINFER_BLOCK_WIDE_REDUCE and is imported instead of REPO's, the `l20` suite adds `block` with the wide reduction and
block-first with the unrolled loops (alone and with the wide reduction), and `gather3` times the same call as `gather`
with four arms: the general scorer, the general scorer with the wide reduction, PR #27's kernel and PR #27's kernel unrolled.
The `dense` suite then has a group `recompute`: `tiled`, `block` and DEEPINFER_BLOCK_PRESCREEN=recompute, the last two
without and with DEEPINFER_BLOCK_WIDE_REDUCE=1.

The engine enables six of these kernels for one chip only, by `mx.device_info()["device_name"]`. For such an arm
this script answers that check with the chip's name (`device` in its row) and for that arm only; the engine is not
changed. `used` in each row counts the kernels the arm really called, so an arm that fell back to the general path
shows it. An arm whose kernel does not build or run here is dropped from its group and its error is printed.

Prints one header line, then one JSON line per capture and arm. Run from the repo's virtualenv.
"""
import argparse
import collections
import contextlib
import hashlib
import io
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
p.add_argument("--suite", action="append", choices=("dense", "radix", "l20", "gather", "gather3"))
p.add_argument("--overlay", type=Path, help="a directory whose deepinfer_mac package is used instead of the repo's")
p.add_argument("--group", action="append", help="groups of the dense suite (default: all)")
p.add_argument("--capture", action="append")
p.add_argument("--reps", type=int, default=6)
p.add_argument("--gather-reps", type=int, default=12)
p.add_argument("--mirror", action="store_true", help="arms after the baseline in reverse order")
a = p.parse_args()
sys.path[:0] = [str(a.repo), str(a.repo / "experiments")]
if a.overlay:
    sys.path.insert(0, str(a.overlay))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import dosa_captured_ab as ab  # noqa: E402
import m4_pro_gather_ab as gather_ab  # noqa: E402
from deepinfer_mac.model import _m5_exact_tiles as m5_tiles  # noqa: E402
from deepinfer_mac.model import flash_indexer_mlx as ix  # noqa: E402
from deepinfer_mac.model import ops  # noqa: E402
from unpack_frontier_captures import DEFAULT, unpack  # noqa: E402

DEV, ARM = "CHIP_MATRIX_DEVICE", "CHIP_MATRIX_ARM"
BIG = str(1 << 30)
T = {"DEEPINFER_DOSA_MIN_KEYS": BIG, "DEEPINFER_DENSE_MODE": "tiled"}
AUTO = {"DEEPINFER_DOSA_MIN_KEYS": BIG, "DEEPINFER_DENSE_MODE": "auto"}
GROUPS = {
    "selection": {
        "tiled": T,
        "scan4": dict(T, DEEPINFER_RADIX_SCAN4="1"),
        "bands": dict(T, DEEPINFER_RADIX_BANDS="1"),
    },
    "queue": {
        "auto": AUTO,
        "queue": dict(AUTO, DEEPINFER_INDEXER_QUEUE="1"),
    },
    "prescreen": {
        "tiled": T,
        "prescreen_gather": dict(T, DEEPINFER_BLOCK_PRESCREEN="1"),
        "prescreen_recompute": dict(T, DEEPINFER_BLOCK_PRESCREEN="recompute"),
    },
    "m1_family": {
        "tiled": T,
        "m1_max_sum4": dict(T, **{DEV: "Apple M1 Max"}),
        "m1_pro_pairs": dict(AUTO, DEEPINFER_M1_PRO_PAIRS="1", **{DEV: "Apple M1 Pro"}),
    },
    "other_chips": {
        "tiled": T,
        "m4_max_dense": dict(AUTO, DEEPINFER_M4_MAX_DENSE="1", **{DEV: "Apple M4 Max"}),
        "m5_dense": dict(T, DEEPINFER_M5_DENSE="1", **{DEV: "Apple M5 Pro"}),
        "m5_exact_tiles": dict(T, DEEPINFER_M5_EXACT_TILES="1", **{DEV: "Apple M5"}),
        "m6_mpp": dict(AUTO, DEEPINFER_M6_MPP="1", **{DEV: "Apple M6"}),
    },
}
SWITCHES = ("DEEPINFER_RADIX_SCAN4", "DEEPINFER_RADIX_BANDS", "DEEPINFER_INDEXER_QUEUE", "DEEPINFER_M1_PRO_PAIRS",
            "DEEPINFER_M4_MAX_DENSE", "DEEPINFER_M5_DENSE", "DEEPINFER_M5_EXACT_TILES", "DEEPINFER_M6_MPP",
            "DEEPINFER_L20_BLOCK_FIRST", "DEEPINFER_M4_PRO_GATHER", "DEEPINFER_SIMD_UNROLL", "DEEPINFER_BLOCK_WIDE_REDUCE",
            DEV, ARM)
ab._MANAGED_ENV = tuple(ab._MANAGED_ENV) + SWITCHES
for key in SWITCHES:
    os.environ.pop(key, None)

real_device_info = mx.device_info
mx.device_info = lambda: dict(real_device_info(), device_name=os.environ[DEV]) if os.environ.get(DEV) else real_device_info()

used = collections.defaultdict(collections.Counter)


def count(module, name, label=None):
    """Count the calls of module.name under the arm that is running."""
    inner = getattr(module, name)

    def outer(*args, **kwargs):
        used[os.environ.get(ARM, "")][label(args, kwargs) if label else name.lstrip("_")] += 1
        return inner(*args, **kwargs)

    setattr(module, name, outer)


count(ops, "_index_head_sum4_kernel")
count(ops, "_index_head_sum_kernel")
count(ix, "_dense_slc_scores", lambda args, kw: "tiles_in_pairs" if kw.get("eval_pairs") else "tiles")
count(ix, "_mpp_dense_scores")
count(ix, "_m4_max_dense_scores")
count(ix, "_queued_dense_scores")
count(ix, "_dense_block_scores")
count(ix, "_l20_block_first")
count(ix, "block_prescreen_recompute_topk")
count(ix, "block_prescreen_topk_from_scores")
count(ix, "_radix_topk_scan4_kernel")
count(ix, "_radix_topk_kernel", lambda args, kw: "radix_banded" if (args and args[0]) or kw.get("banded") else "radix_default")
count(ix, "_gather_four_blocks_kernel", lambda args, kw: "gather_four_blocks_unrolled" if (args and args[0]) or kw.get("unroll") else "gather_four_blocks_kernel")
count(ix, "_score_blocks_kernel", lambda args, kw: "score_blocks_wide" if kw.get("wide") else "score_blocks_kernel")
count(ix, "_l20_block_scores_kernel", lambda args, kw: "l20_block_scores_unrolled" if (args and args[0]) or kw.get("unroll") else "l20_block_scores_kernel")
count(ix, "_score_max32_blocks_kernel", lambda args, kw: "score_max32_wide" if kw.get("wide") else "score_max32_kernel")
count(ix, "_refine_prescreen_32_kernel", lambda args, kw: "refine_prescreen_wide" if kw.get("wide") else "refine_prescreen_kernel")
HAS_OPTIONS = hasattr(ix, "_simd_unroll") and hasattr(ix, "_wide_reduce")
if HAS_OPTIONS:  # PR #20's recompute beside `block`, each without and with the wide reduction
    BLOCK, RECOMPUTE = dict(T, DEEPINFER_DENSE_MODE="block"), dict(T, DEEPINFER_BLOCK_PRESCREEN="recompute")
    GROUPS["recompute"] = {"tiled": T, "block": BLOCK, "block_wide": dict(BLOCK, DEEPINFER_BLOCK_WIDE_REDUCE="1"),
                           "prescreen_recompute": RECOMPUTE,
                           "prescreen_recompute_wide": dict(RECOMPUTE, DEEPINFER_BLOCK_WIDE_REDUCE="1")}
count(m5_tiles, "run", lambda args, kw: "m5_exact_tiles")


def reason(exc) -> str:
    """The first line of an exception and its compiler error lines."""
    lines = str(exc).splitlines() or [""]
    errors = [ln.strip() for ln in lines[1:] if "error" in ln.lower()]
    return (f"{type(exc).__name__}: {lines[0].strip()}" + "".join(" | " + ln for ln in errors[:4]))[:1200]


def swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(out.split("used =")[1].split("M")[0])


def emit(**row):
    print(json.dumps(row), flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as raw:
        q, w, keys = [mx.array(raw[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        visible = mx.array(raw["visible"], mx.int32)
        truth = mx.array(raw["topk"], mx.int32)
    mx.eval(q, w, keys, visible, truth)
    return q, w, keys, visible, truth


def set_env(env, arm):
    for key in ab._MANAGED_ENV:
        os.environ.pop(key, None)
    os.environ.update({k: str(v) for k, v in env.items()})
    os.environ[ARM] = arm


def ordered(names):
    """The baseline first; the other arms as given, or reversed with --mirror."""
    return names[:1] + (names[:0:-1] if a.mirror else names[1:])


def stats(ms):
    return dict(median_ms=median(ms), min_ms=min(ms), max_ms=max(ms), trials_ms=[round(x, 4) for x in ms])


def dense_suite(path, groups):
    q, w, keys, visible, truth = load(path)
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=truth.shape[1], index_n_heads=32, index_head_dim=128,
                                             candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    for group in groups:
        names, specs = ordered(list(GROUPS[group])), {}
        for name in names:  # one call outside the timing: an arm that cannot run here is reported and left out
            env = dict(GROUPS[group][name], **{ARM: f"{group}/{name}"})
            try:
                set_env(env, env[ARM])
                mx.eval(ix.run_flash_indexer(attn, q, w, visible, keys, len(keys), None, profile={}))
                specs[name] = env
            except Exception as exc:  # noqa: BLE001
                emit(suite="dense", group=group, capture=path.name, mode=name, device=env.get(DEV),
                     error=reason(exc))
        used.clear()
        base = mx.get_active_memory()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ab.measure(path, a.reps, specs)
        for line in buf.getvalue().splitlines():
            row = json.loads(line)
            name = row["mode"]
            row.update(suite="dense", group=group, device=specs[name].get(DEV),
                       env={k: v for k, v in specs[name].items() if k not in (DEV, ARM)},
                       paths=sorted({str(t["profile"].get("dense_mode")) for t in row["trials"]}),
                       used=dict(used[f"{group}/{name}"]), swap_used_mb=swap_used_mb(),
                       peak_above_base_gib=round((row["peak_mlx_bytes"] - base) / 2**30, 3),
                       trials_ms=[round(t["ms"], 4) for t in row["trials"]])
            del row["trials"]
            emit(**row)


def radix_suite(path):
    q, w, keys, visible, truth = load(path)
    set_env(T, "radix/scores")
    scores = ix._dense_slc_scores(q, w, keys)
    mx.eval(scores)
    arms = {"default": {}, "scan4": {"DEEPINFER_RADIX_SCAN4": "1"}, "bands": {"DEEPINFER_RADIX_BANDS": "1"}}
    names = ordered(list(arms))
    used.clear()
    ms, same, exact = {n: [] for n in names}, {n: True for n in names}, {n: True for n in names}
    reference = None
    for rep in range(-1, a.reps):
        for name in (names if rep % 2 else names[::-1]) if rep >= 0 else names:
            set_env(arms[name], f"radix/{name}")
            start = perf_counter()
            ids = ix.radix_topk_sorted(scores, visible, truth.shape[1], pad_to=truth.shape[1])
            mx.eval(ids)
            elapsed = (perf_counter() - start) * 1000
            if reference is None:
                reference = ids
            if rep >= 0:
                ms[name].append(elapsed)
                same[name] &= bool(mx.array_equal(ids, reference).item())
                exact[name] &= bool(mx.array_equal(ids, truth).item())
    for name in names:
        emit(suite="radix", capture=path.name, mode=name, queries=len(q), keys=len(keys), topk=truth.shape[1],
             exact_dense=same[name], exact_capture=exact[name], used=dict(used[f"radix/{name}"]), **stats(ms[name]))


def l20_suite(path):
    q, w, keys, visible, truth = load(path)
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                                             candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=True)
    arms = {"tiled": T, "block": dict(T, DEEPINFER_DENSE_MODE="block"), "block_first": dict(AUTO, DEEPINFER_L20_BLOCK_FIRST="1")}
    if HAS_OPTIONS:
        arms.update(block_wide=dict(arms["block"], DEEPINFER_BLOCK_WIDE_REDUCE="1"),
                    block_first_unrolled=dict(arms["block_first"], DEEPINFER_SIMD_UNROLL="1"),
                    block_first_unrolled_wide=dict(arms["block_first"], DEEPINFER_SIMD_UNROLL="1", DEEPINFER_BLOCK_WIDE_REDUCE="1"))
    names = ordered(list(arms))
    used.clear()
    ms, peak, paths = {n: [] for n in names}, {n: 0 for n in names}, {n: set() for n in names}
    tok, blk = {n: True for n in names}, {n: True for n in names}
    reference = None
    base = mx.get_active_memory()
    for rep in range(-1, a.reps):
        for name in (names if rep % 2 else names[::-1]) if rep >= 0 else names:
            set_env(dict(arms[name], DEEPINFER_DOSA_PP="0"), f"l20/{name}")
            shared, profile = SimpleNamespace(), {}
            mx.reset_peak_memory()
            start = perf_counter()
            ids = ix.run_flash_indexer(attn, q, w, visible, keys, len(keys), shared, profile=profile)
            mx.eval(ids, shared.candidate_blocks)
            elapsed = (perf_counter() - start) * 1000
            if reference is None:
                reference = (ids, shared.candidate_blocks)
            if rep >= 0:
                ms[name].append(elapsed)
                peak[name] = max(peak[name], mx.get_peak_memory())
                paths[name].add(str(profile.get("dense_mode")))
                tok[name] &= bool(mx.array_equal(ids, reference[0]).item())
                blk[name] &= bool(mx.array_equal(shared.candidate_blocks, reference[1]).item())
    for name in names:
        emit(suite="l20", capture=path.name, mode=name, queries=len(q), keys=len(keys), topk=512, candidate_blocks=2048,
             exact_tokens=tok[name], exact_blocks=blk[name], exact_capture=None, paths=sorted(paths[name]),
             used=dict(used[f"l20/{name}"]), peak_mlx_bytes=peak[name],
             peak_above_base_gib=round((peak[name] - base) / 2**30, 3), **stats(ms[name]))


def gather_suite(path):
    for key in ab._MANAGED_ENV:
        os.environ.pop(key, None)
    os.environ[DEV] = "Apple M4 Pro"
    os.environ[ARM] = "gather"
    used.clear()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            gather_ab.measure(path, a.gather_reps)
    except Exception as exc:  # noqa: BLE001
        emit(suite="gather", capture=path.name, device="Apple M4 Pro", error=reason(exc))
        return
    finally:
        os.environ.pop(DEV, None)
        os.environ.pop("DEEPINFER_M4_PRO_GATHER", None)
    for line in buf.getvalue().splitlines():
        row = json.loads(line)
        row.update(suite="gather", device="Apple M4 Pro", used=dict(used["gather"]))
        emit(**row)


def gather3_suite(path):
    q, w, keys, visible, truth = load(path)
    set_env({}, "gather3/blocks")
    dense = ix._dense_block_scores(q, w, keys, visible)
    blocks = ix.select_candidate_block_ids(dense, visible, 2048)
    mx.eval(blocks)
    del dense
    four = {"DEEPINFER_M4_PRO_GATHER": "1", DEV: "Apple M4 Pro"}
    arms = {"general": {}, "general_wide": {"DEEPINFER_BLOCK_WIDE_REDUCE": "1"},
            "four_blocks": four, "four_blocks_unrolled": dict(four, DEEPINFER_SIMD_UNROLL="1")}
    names = ordered(list(arms))
    used.clear()
    ms, peak = {n: [] for n in names}, {n: 0 for n in names}
    ids_ok, bits_ok = {n: True for n in names}, {}
    reference = None
    for name in names:  # the scores themselves, bit for bit against the general scorer
        set_env(arms[name], f"gather3/{name}/scores")
        scores = ix._gathered_scores(q, w, keys, blocks, visible).view(mx.uint16)
        mx.eval(scores)
        reference = scores if reference is None else reference
        bits_ok[name] = bool(mx.array_equal(scores, reference).item())
    for rep in range(-2, a.gather_reps):
        for name in (names if rep % 2 else names[::-1]):
            set_env(arms[name], f"gather3/{name}")
            mx.reset_peak_memory()
            start = perf_counter()
            ids = ix.score_candidate_blocks_topk(q, w, keys, blocks, visible, 512)
            mx.eval(ids)
            elapsed = (perf_counter() - start) * 1000
            if rep >= 0:
                ms[name].append(elapsed)
                peak[name] = max(peak[name], mx.get_peak_memory())
                ids_ok[name] &= bool(mx.array_equal(ids, truth).item())
    for name in names:
        emit(suite="gather3", capture=path.name, mode=name, device=arms[name].get(DEV), queries=len(q), keys=len(keys),
             blocks=blocks.shape[1], exact_scores=bits_ok[name], exact_ids=ids_ok[name], used=dict(used[f"gather3/{name}"]),
             peak_mlx_bytes=peak[name], **stats(ms[name]))


mx.set_cache_limit(512 << 20)
info = real_device_info()
suites = a.suite or ["dense", "radix", "l20", "gather"]
groups = a.group or list(GROUPS)
indexer = Path(ix.__file__)
emit(header=True, device=info.get("device_name"), memory_gib=info["memory_size"] / 2**30,
     recommended_gib=round(info["max_recommended_working_set_size"] / 2**30, 2), mlx=mx.__version__,
     suites=suites, groups=groups, reps=a.reps, gather_reps=a.gather_reps, mirror=a.mirror,
     swap_used_mb=swap_used_mb(), indexer_sha1=hashlib.sha1(indexer.read_bytes()).hexdigest()[:12],
     ops_sha1=hashlib.sha1(Path(ops.__file__).read_bytes()).hexdigest()[:12], overlay=bool(a.overlay))
with TemporaryDirectory(prefix="deepinfer-index-") as directory:
    out = Path(directory)
    unpack(DEFAULT, out)
    for capture in a.capture or ab.CAPTURES:
        if "dense" in suites:
            dense_suite(out / capture, groups)
        if "radix" in suites:
            radix_suite(out / capture)
        if "l20" in suites:
            l20_suite(out / capture)
        if "gather" in suites:
            gather_suite(out / capture)
        if "gather3" in suites:
            gather3_suite(out / capture)
        mx.clear_cache()

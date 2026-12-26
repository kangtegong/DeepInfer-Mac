"""No-model checks behind the gather window, without pytest (the M1 here has none).

    python no_model_checks.py [out.npz]        # from the repo root; prints one JSON line

1. MLX's batched `gather_qmm_rhs` kernel gives a (row, slot) pair the same bits in any launch: with every
   pair repeated, as one pair alone, as one slot alone (`tests/test_qwen_gather_window.py` checks the same).
2. With a path, saves both kernels' outputs for one fixed input, to compare two Macs bit for bit.
"""
import json
import platform
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path.cwd() / "scripts"))
import qwen_slab_engine as q


def slab(slots, rows=64, dim=128, seed=0):
    rng = np.random.default_rng(seed)
    packed = mx.array(rng.integers(0, 2**32, size=(slots, rows, dim * 4 // 32), dtype=np.uint32))
    scales = mx.array((rng.standard_normal((slots, rows, dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    biases = mx.array((rng.standard_normal((slots, rows, dim // 64)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    return packed, scales, biases, 4


def qmm(x, p, slots, sorted_indices=True):
    o = mx.gather_qmm(x, *p[:3], rhs_indices=mx.array(slots), transpose=True, group_size=64, bits=p[3], sorted_indices=sorted_indices)
    return np.array(o.astype(mx.float32))


p = (slab(200), None, slab(200, seed=1))
x = mx.array(np.random.default_rng(5).standard_normal((256, 1, 128)).astype(np.float32)).astype(mx.bfloat16)
slots = np.repeat(np.array([3, 17, 20, 44, 51, 60, 77, 91, 102, 118, 131, 140, 155, 163, 178, 199], dtype=np.uint32), 16)
w, s, _ = q._gather_window(p, slots)
batched = qmm(x, w[0], s)                                             # 256 pairs over 16 gathered slots
same = []
for pick in (np.arange(0, 256, 16), np.array([5]), np.arange(40, 48)):   # one row per slot; one pair; one slot
    w, s, repeat = q._gather_window(p, slots[pick])
    xr = x[mx.array(np.repeat(pick, repeat).astype(np.uint32))]
    same.append(bool(np.array_equal(qmm(xr, w[0], s)[::repeat], batched[pick])))
per_pair = qmm(x, p[0], slots, sorted_indices=False)
if len(sys.argv) > 1:
    np.savez_compressed(sys.argv[1], batched=batched, per_pair=per_pair)
print(json.dumps({"machine": platform.machine(), "mlx": mx.__version__,
                  "pair_bits_equal_when_repeated_alone_one_slot": same,
                  "batched_equals_per_pair_kernel": bool(np.array_equal(per_pair, batched)),
                  "batched_vs_per_pair_max_abs_diff_over_max_abs": round(float(np.abs(per_pair - batched).max() / np.abs(batched).max()), 5)}))

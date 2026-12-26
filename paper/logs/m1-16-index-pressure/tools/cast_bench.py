"""What one float -> BF16 rounding costs on this GPU, next to IEEE half and to the same rounding in integer operations.

A Metal kernel with one thread per input value does K rounds of `acc += ROUND(v * c_k)` and writes acc; the variants
differ only in ROUND. `none` adds the product unrounded, so (variant - none) / (N * K) is the cost of one rounding.

    python cast_bench.py [--n 4194304] [--k 64] [--reps 9]

Prints one JSON line per variant and a summary line. No model, no repo.
"""
import argparse
import hashlib
import json
import time
from statistics import median

import mlx.core as mx
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=1 << 22)
p.add_argument("--k", type=int, default=64)
p.add_argument("--reps", type=int, default=9)
a = p.parse_args()

HEADER = """
#include <metal_stdlib>
using namespace metal;
inline float round_int(float x) {  // round to nearest even at bit 16, on the float's bits
    uint u = as_type<uint>(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return as_type<float>(u & 0xFFFF0000u);
}
"""
ROUND = {
    "none": "t",
    "bfloat": "(float)static_cast<bfloat>(t)",
    "half": "(float)static_cast<half>(t)",
    "int": "round_int(t)",
}
SOURCE = """
    uint i = thread_position_in_grid.x;
    float v = x[i];
    float acc = 0.0f;
    for (int k = 0; k < %d; ++k) {
        float t = v * (1.0f + 0.001f * (float)k);
        acc += %s;
    }
    out[i] = acc;
"""
rng = np.random.default_rng(0)
x = mx.array(rng.uniform(0.5, 2.0, a.n).astype(np.float32))
mx.eval(x)
kernels = {name: mx.fast.metal_kernel(name=f"cast_{name}", input_names=["x"], output_names=["out"], header=HEADER, source=SOURCE % (a.k, expr))
           for name, expr in ROUND.items()}


def run(name):
    out = kernels[name](inputs=[x], grid=(a.n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(a.n,)], output_dtypes=[mx.float32])[0]
    t = time.perf_counter()
    mx.eval(out)
    return time.perf_counter() - t, out


for name in ROUND:  # compile and warm
    run(name)
    run(name)
times = {name: [] for name in ROUND}
sha = {}
for r in range(a.reps):
    for name in (list(ROUND) if r % 2 == 0 else list(ROUND)[::-1]):
        dt, out = run(name)
        times[name].append(dt)
        if name not in sha:
            sha[name] = hashlib.sha256(np.array(out).tobytes()).hexdigest()[:12]
info = mx.device_info()
base = median(times["none"])
for name in ROUND:
    m = median(times[name])
    print(json.dumps(dict(row=name, median_ms=round(1e3 * m, 3), min_ms=round(1e3 * min(times[name]), 3), max_ms=round(1e3 * max(times[name]), 3),
                          ps_per_rounding=None if name == "none" else round(1e12 * (m - base) / (a.n * a.k), 2), out_sha=sha[name],
                          same_bits_as_bfloat=sha[name] == sha["bfloat"])), flush=True)
print(json.dumps(dict(summary=True, device=info.get("device_name"), mlx=mx.__version__, n=a.n, k=a.k, reps=a.reps,
                      bfloat_over_half=round((median(times["bfloat"]) - base) / max(median(times["half"]) - base, 1e-12), 2),
                      bfloat_over_int=round((median(times["bfloat"]) - base) / max(median(times["int"]) - base, 1e-12), 2))), flush=True)

"""Base M1: stock, split and SCAN4 on the published Layer 2 captures.

Same inputs, checks and timing boundary as experiments/m4_radix_split_ab.py.
Arms rotate through all six orders. IDs are compared outside the timed region.
"""
import argparse, itertools, json, os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import DEFAULT, unpack

MODES = ("stock", "split", "scan4")
ORDERS = list(itertools.permutations(MODES))


def switch(mode):
    os.environ["DEEPINFER_M1_RADIX_SPLIT"] = "1" if mode == "split" else "0"
    os.environ["DEEPINFER_RADIX_SCAN4"] = "1" if mode == "scan4" else "0"


def measure(fn, truth, rounds, **meta):
    times = {m: [] for m in MODES}
    peaks = dict.fromkeys(MODES, 0)
    for i in range(-6, rounds):
        for mode in ORDERS[i % 6]:
            switch(mode)
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = fn()
            mx.eval(ids)
            us = (perf_counter_ns() - start) / 1000
            extra = mx.get_peak_memory() - before
            np.testing.assert_array_equal(np.asarray(ids), truth)
            del ids
            if i >= 0:
                times[mode].append(round(us, 1))
                peaks[mode] = max(peaks[mode], extra)
    print(json.dumps(dict(**meta, rounds=rounds, median_us={m: round(median(t), 2) for m, t in times.items()},
                          peak_extra_bytes=peaks, exact=True, trials_us=times)), flush=True)


def replay(path, rows, rounds, trim=False):
    with np.load(path, allow_pickle=False) as data:
        q, w = [mx.array(data[name][-rows:]).view(mx.bfloat16) for name in ("q", "w")]
        keys = mx.array(data["keys"]).view(mx.bfloat16)
        vis = mx.array(data["visible"][-rows:], mx.int32)
        truth = data["topk"][-rows:]
        if trim:
            keys = keys[:int(data["visible"][-rows:].max())]
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    mx.eval(q, w, keys, vis)
    meta = dict(capture=path.name, rows=rows, keys=len(keys), mlx=mx.__version__,
                device=mx.device_info()["device_name"])
    switch("stock")
    scores = ix._dense_slc_scores(q, w, keys)
    mx.eval(scores)
    np.testing.assert_array_equal(np.asarray(ix.radix_topk_sorted(scores, vis, 512)), truth)
    measure(lambda: ix.radix_topk_sorted(scores, vis, 512), truth, rounds, part="select", **meta)
    measure(lambda: ix.run_flash_indexer(attn, q, w, vis, keys, len(keys), None), truth, rounds,
            part="indexer", **meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 8, 9, 16, 32])
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    assert a.rounds > 0 and a.rounds % 6 == 0
    assert mx.device_info()["device_name"] == "Apple M1" and mx.default_device() == mx.gpu
    assert not any(k.startswith("DEEPINFER_") for k in os.environ)
    mx.set_cache_limit(96 << 20)
    with TemporaryDirectory() as tmp:
        unpack(DEFAULT, Path(tmp))
        cases = [(f"m4-layer2-{p}.npz", r, False) for p in (262144, 393216, 524288) for r in a.rows]
        if 16 in a.rows:
            cases.append(("m4-layer2-393216-coherent16.npz", 16, True))
        for name, r, trim in reversed(cases) if a.reverse else cases:
            replay(Path(tmp) / name, r, a.rounds, trim)

#!/usr/bin/env python3
"""Run the Qwen slab engine with `_gather_window` wrapped and count what the window does to each launch.

    DEEPINFER_QWEN_GATHER_WINDOW=1 python window_count.py <repo> single <slab> --rows 256 --prompts 16 --steps 24 --cache-gb 0.6

At exit one `gather_window {...}` line: for the launches of streamed groups in wide waves, how many pairs went
out as they were (MLX already batches them), over the group's slot span as a view (no copy), or over its
distinct slots gathered into compact arrays (a copy of those slots' weights: `gathered_weight_bytes`), and how
many extra pairs were launched because a group repeated its pairs (`repeated_pairs_added`). `per_step` has
what each decode step added to those counts (step 0's entry also holds the prefill before it).
With the option unset the engine never calls `_gather_window` and every count is 0.
With WINDOW_COUNT_TIME=1 every gathered copy is evaluated on its own before its launch and the time summed
(`gather_eval_s`); that run's tok/s is not comparable with the others.
"""
import atexit
import json
import os
import sys
import time

import numpy as np

repo = sys.argv[1]
sys.path[:0] = [repo, repo + "/scripts"]
import qwen_slab_engine as engine  # noqa: E402

original = engine._gather_window
stat = {k: 0 for k in ("launches", "pairs", "as_is_launches", "as_is_pairs", "view_launches", "view_pairs",
                       "gathered_launches", "gathered_pairs", "gathered_slots", "gathered_weight_bytes",
                       "repeated_launches", "repeated_pairs_added", "pairs_launched", "slab_slots_sum")}
repeats = {}
TIMED = os.environ.get("WINDOW_COUNT_TIME") == "1"
if TIMED:
    import mlx.core as mx

    stat["gather_eval_s"] = 0.0


def slot_bytes(projections) -> int:
    """Bytes of one slot over the three projections' packed weights, scales and biases."""
    return sum(int(x.nbytes) // int(x.shape[0]) for p in projections if p is not None for x in p[:3])


def counted(projections, pair_slots):
    out = original(projections, pair_slots)
    b, slots = int(pair_slots.size), int(projections[0][0].shape[0])
    stat["launches"] += 1
    stat["pairs"] += b
    stat["slab_slots_sum"] += slots
    stat["pairs_launched"] += int(out[1].size)
    lo, hi = int(pair_slots[0]), int(pair_slots[-1]) + 1
    if b >= 16 and b // slots >= 4:
        kind = "as_is"
    elif b >= 16 and b // (hi - lo) >= 4:
        kind = "view"
    else:
        kind = "gathered"
        distinct = int(np.unique(pair_slots).size)
        stat["gathered_slots"] += distinct
        stat["gathered_weight_bytes"] += distinct * slot_bytes(projections)
        if TIMED:
            start = time.perf_counter()
            mx.eval(*[x for p in out[0] if p is not None for x in p[:3]])
            stat["gather_eval_s"] += time.perf_counter() - start
    stat[kind + "_launches"] += 1
    stat[kind + "_pairs"] += b
    if out[2] > 1:
        stat["repeated_launches"] += 1
        stat["repeated_pairs_added"] += b * (out[2] - 1)
        repeats[out[2]] = repeats.get(out[2], 0) + 1
    return out


marks = []  # the counters as they stood when the engine printed each `[single] step` line


def stepped_print(*args, **kwargs):
    if args and isinstance(args[0], str) and args[0].startswith("[single] step"):
        marks.append(dict(stat))
    print(*args, **kwargs)


def per_step():
    """What each decode step added. Step 0's entry also holds whatever ran before it (the prefill)."""
    before = [{k: 0 for k in stat}] + marks[:-1]
    return [{k: (round(m[k] - b[k], 6) if isinstance(m[k], float) else m[k] - b[k]) for k in stat} for m, b in zip(marks, before)]


engine._gather_window = counted
engine.print = stepped_print
atexit.register(lambda: print("gather_window " + json.dumps({**stat, "repeat_factors": repeats, "per_step": per_step()}), flush=True))
sys.argv = [repo + "/scripts/qwen_slab_engine.py", *sys.argv[2:]]
engine.main()

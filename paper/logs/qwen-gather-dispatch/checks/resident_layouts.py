"""Resident models whose slabs are fragmented in four ways against a contiguous one (7-layer test model, 0.5 GiB).

    python resident_layouts.py <repository checkout> <work directory> <1 or ''>

The last argument is DEEPINFER_QWEN_GATHER_WINDOW. Every layout runs six prompt shapes for three greedy steps with
resident=True and is compared, token IDs and logit elements, with a model loaded layer by layer.
resident_layouts.txt is the output on the M4 (MLX 0.33.0).
"""
import os
import sys
from pathlib import Path

os.environ["DEEPINFER_QWEN_GATHER_WINDOW"] = sys.argv[3]
tree, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(tree / "scripts"))
sys.path.insert(0, str(tree / "tests"))

import numpy as np  # noqa: E402
import qwen_slab_engine as q  # noqa: E402

root = work / "slab"
if not root.exists():
    from convert_qwen_slabs import convert_checkpoint
    from test_cross_model_generality import _make_synthetic_qwen_checkpoint
    work.mkdir(parents=True, exist_ok=True)
    convert_checkpoint(_make_synthetic_qwen_checkpoint(work / "ckpt", is_moe=True), root)
rng = np.random.default_rng(11)
SETS = {name: [rng.integers(3, 256, n).tolist() for n in lengths] for name, lengths in {
    "70 x 3 (wide decode)": [3] * 70, "8 x 30 (wide flat prefill)": [30] * 8, "17 x 4": [4] * 17,
    "3,5,7 ragged": [3, 5, 7], "70 x 20 (streamed prefill, wide decode)": [20] * 70, "96 x 2": [2] * 96}.items()}


def loads(kind, model):
    keys = [layer.key for layer in model.layers.values()]
    if kind == "expert-major":
        return [(k, e) for e in range(16) for k in keys]
    if kind == "half interleaved":
        return [(k, e) for k in keys[:3] for e in range(16)] + [(k, e) for e in range(16) for k in keys[3:]]
    if kind == "random":
        order = [(k, e) for k in keys for e in range(16)]
        np.random.default_rng(5).shuffle(order)
        return [tuple(x) for x in order]
    if kind == "pairs of layers":
        return [(k, e) for a in range(0, len(keys), 2) for e in range(16) for k in keys[a:a + 2]]
    return []


def run(kind):
    model = q.QwenSlabModel(root, cache_gb=0.5)
    try:
        for key, e in loads(kind, model):
            model.store.get_slots(key, [int(e)])
        out = {name: [(ids, np.array(lg)) for ids, lg in q.slab_greedy_batch_steps(model, prompts, 3, resident=True)]
               for name, prompts in SETS.items()}
        # What each layer bound: its contiguous run, its slots in slot order (the review fix), or nothing.
        state = ["run" if layer.prefill_slots is not None else
                 "compact" if getattr(layer, "compact_slots", None) is not None else "none" for layer in model.layers.values()]
        return out, state
    finally:
        model.close()


ref, state = run("contiguous")
print(f"flag={sys.argv[3]!r} contiguous: {state}")
bad = 0
for kind in ("expert-major", "half interleaved", "random", "pairs of layers"):
    got, state = run(kind)
    print(f"{kind}: {state}")
    for name in SETS:
        ids = sum(x != y for s, t in zip(got[name], ref[name]) for x, y in zip(s[0], t[0]))
        logits = sum(int((s[1] != t[1]).sum()) for s, t in zip(got[name], ref[name]))
        bad += bool(ids or logits)
        print(f"   {name}: token IDs differing {ids}, logit elements differing {logits}")
print("ALL EQUAL TO CONTIGUOUS" if not bad else f"{bad} CASES DIFFER")

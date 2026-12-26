"""Layers 0..N-1 of DeepSeek-V4.1-Flash on the real converted weights: one prefill of a real text.

Built as scripts/real_check.py builds the first N layers (real dense weights, real expert files through ExpertStore,
Engram rows range-read from the Hub). The engine is not changed. Every sorted prefill launch of MoE._experts_into is
recorded: its pairs, the slab's slot count, the slot span and the distinct slots, and which MLX kernel that gives it
(batched when pairs >= 16 and pairs // slots >= 4, MLX 0.33.0 GatherQMM::eval_gpu).

  python ds_prefill.py N --tokens 4096 --cache-gb 8 [--window] [--arm name]

--window hands each launch that would miss the batched kernel its slot span as a view, or else its distinct slots
gathered, from outside the engine (a wrapper around deepinfer_mac.model.model._slab_ffn), as PR #41 does for Qwen.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("--tokens", type=int, default=4096)
ap.add_argument("--cache-gb", type=float, default=8.0)
ap.add_argument("--passes", type=int, default=2, help="the first pass also fetches the Engram rows")
ap.add_argument("--window", action="store_true")
ap.add_argument("--arm", default="")
ap.add_argument("--text", default="", help="file whose text is the prompt (default: the repository's README.md and docs)")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parent))
ap.add_argument("--engram-cache", default="", help="file that keeps the Engram rows fetched from the Hub between runs")
ap.add_argument("--engram-missing", default="zeros", choices=("fetch", "zeros", "error"),
                help="a row that is not in --engram-cache: range-read it from the Hub, use zeros (as scripts/decode_speed.py stubs the table), or stop")
a = ap.parse_args()

sys.argv = [sys.argv[0], str(a.n)]
sys.path[:0] = [a.repo, str(Path(a.repo) / "scripts")]
from deepinfer_mac.convert import hf  # noqa: E402

hf.ENDPOINTS = ["https://huggingface.co", "https://huggingface.co"]  # Engram rows from Hugging Face only
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from deepinfer_mac import store as S  # noqa: E402


class Store(S.ExpertStore):
    """real_check.py builds its store at import with 8 GiB; this gives it --cache-gb instead (one store, one slab)."""

    def __init__(self, root, budget_bytes, *args, **kw):
        super().__init__(root, int(a.cache_gb * (1 << 30)), *args, **kw)


S.ExpertStore = Store
import real_check as R  # noqa: E402
import subprocess  # noqa: E402

import deepinfer_mac  # noqa: E402

ENGINE = Path(deepinfer_mac.__file__).resolve().parent.parent
assert ENGINE == Path(a.repo).resolve(), f"deepinfer_mac was imported from {ENGINE}"
HEAD = subprocess.run(["git", "-C", str(ENGINE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
DIRTY = bool(subprocess.run(["git", "-C", str(ENGINE), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
from deepinfer_mac.engine import build_chat  # noqa: E402
from deepinfer_mac.model import model as M  # noqa: E402

launches = []
orig_ffn, orig_per = M._slab_ffn, M._per_expert_ffn
per_expert = [0, 0]


def kernel(pairs, slots):
    return pairs >= 16 and pairs // slots >= 4


def slab_ffn(xr, rhs, wk, limit, p1, p3, p2):
    if xr.ndim != 3:  # decode: traced inside mx.compile, 6 pairs
        return orig_ffn(xr, rhs, wk, limit, p1, p3, p2)
    idx = np.array(rhs).astype(np.int64)
    pairs, slots = int(idx.size), int(p1[0].shape[0])
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    distinct = np.unique(idx)
    how = "batched" if kernel(pairs, slots) else "span" if kernel(pairs, hi - lo) else "distinct" if kernel(pairs, distinct.size) else "none"
    launches.append((pairs, slots, hi - lo, int(distinct.size), how, layer_now[0]))
    if a.window and how == "span":
        cut = lambda p: (p[0][lo:hi], p[1][lo:hi], p[2][lo:hi], p[3])
        return orig_ffn(xr, mx.array(idx - lo, mx.uint32), wk, limit, cut(p1), cut(p3), cut(p2))
    if a.window and how == "distinct":
        take = mx.array(distinct.astype(np.uint32))
        cut = lambda p: (p[0][take], p[1][take], p[2][take], p[3])
        return orig_ffn(xr, mx.array(np.searchsorted(distinct, idx).astype(np.uint32)), wk, limit, cut(p1), cut(p3), cut(p2))
    return orig_ffn(xr, rhs, wk, limit, p1, p3, p2)


def per_expert_ffn(xr, weights, rhs, *rest):
    per_expert[0] += 1
    per_expert[1] += int(len(rhs))
    return orig_per(xr, weights, rhs, *rest)


orig_into, layer_now = M.MoE._experts_into, [""]


def experts_into(self, y, x, xq, w, idx_np, group):
    layer_now[0] = self.key
    return orig_into(self, y, x, xq, w, idx_np, group)


M._slab_ffn, M._per_expert_ffn, M.MoE._experts_into = slab_ffn, per_expert_ffn, experts_into

if a.text:
    text = Path(a.text).read_text()
else:
    docs = [Path(a.repo) / "README.md"] + sorted((Path(a.repo) / "docs").glob("*.md"))
    text = "\n\n".join(p.read_text() for p in docs)
ids = list(build_chat(R.ROOT, [{"role": "user", "content": text}])[0])[: a.tokens]
assert len(ids) == a.tokens, f"the text gives only {len(ids)} tokens"
def engram_load():
    if a.engram_cache and Path(a.engram_cache).exists():
        z = np.load(a.engram_cache)
        for (layer, row), v in zip(z["keys"].tolist(), z["rows"]):
            R.ENGRAM.rows[(layer, row)] = v


def engram_save():
    if a.engram_cache:
        keys = sorted(R.ENGRAM.rows)
        np.savez(a.engram_cache, keys=np.array(keys, dtype=np.int64).reshape(-1, 2), rows=np.stack([R.ENGRAM.rows[k] for k in keys]))


engram_load()
engram_zero_rows = [0]


def engram_absent(layer, row):
    if a.engram_missing == "error":
        raise RuntimeError(f"Engram row {(layer, row)} is not in {a.engram_cache}")
    engram_zero_rows[0] += 1
    return np.zeros(256, np.float32)


if a.engram_missing != "fetch":
    R.ENGRAM._fetch = engram_absent  # no request leaves this machine
ours = R.build_ours(a.n)
print(json.dumps(dict(kind="setup", arm=a.arm, engine_commit=HEAD, engine_modified=DIRTY, n_layers=a.n, tokens=len(ids), cache_gb=a.cache_gb, window=a.window, expert_batch=M.MoE.EXPERT_BATCH,
                      slots={k: s.slots for k, s in list(R.STORE.slabs.items())[:3]}, request_limit={k: s.request_limit for k, s in list(R.STORE.slabs.items())[:3]},
                      mlx=mx.__version__)), flush=True)

for p in range(a.passes):
    del launches[:]
    per_expert[:] = [0, 0]
    s0 = dict(R.STORE.stats)
    st = ours.new_state()
    t_start = time.time()
    lg = ours.forward(st, ids)
    mx.eval(lg)
    t_end = time.time()
    s1 = R.STORE.stats
    out = np.array(lg.astype(mx.float32))
    if p == 0 and a.engram_missing == "fetch":
        engram_save()
    by = {}
    layers = {}
    for pairs, slots, span, distinct, how, layer in launches:
        d = by.setdefault(how, [0, 0])
        d[0] += 1
        d[1] += pairs
        e = layers.setdefault(layer, {})
        e[how] = e.get(how, 0) + pairs
    q = lambda v: [int(np.percentile(v, x)) for x in (10, 50, 90)] if v else None
    print(json.dumps(dict(
        kind="pass", arm=a.arm, n_layers=a.n, index=p, window=a.window, t_start=t_start, t_end=t_end, prefill_s=round(t_end - t_start, 2),
        tok_s=round(len(ids) / (t_end - t_start), 1), launches=len(launches), pairs=sum(x[0] for x in launches),
        by_kernel={k: dict(launches=v[0], pairs=v[1]) for k, v in sorted(by.items())},
        pairs_by_layer=layers,
        pairs_p10_50_90=q([x[0] for x in launches]), slots=sorted({x[1] for x in launches}), span_p10_50_90=q([x[2] for x in launches]),
        distinct_p10_50_90=q([x[3] for x in launches]), per_expert_calls=per_expert[0], per_expert_pairs=per_expert[1],
        ssd_gb=round((s1["bytes"] - s0["bytes"]) / 1e9, 2), ssd_wait_s=round(s1["wait_s"] - s0["wait_s"], 2),
        experts_hit=s1["hits"] - s0["hits"], experts_missed=s1["misses"] - s0["misses"],
        argmax=int(out.reshape(-1, out.shape[-1])[-1].argmax()), logits_sha=hashlib.sha1(out.tobytes()).hexdigest()[:16],
        finite=bool(np.isfinite(out).all()), peak_mlx_gib=round(mx.get_peak_memory() / (1 << 30), 2),
        engram_rows_real=len(R.ENGRAM.rows) - engram_zero_rows[0], engram_rows_zero=engram_zero_rows[0],
    )), flush=True)

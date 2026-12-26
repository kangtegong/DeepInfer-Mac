"""Layers 0..N-1 of DeepSeek-V4.1-Flash on the real converted weights: a long prefill, with the index stage recorded.

Built as scripts/real_check.py builds the first N layers (real dense weights, real expert files through ExpertStore).
The prompt is fed in 4096-token chunks as deepinfer_mac.engine.LLM feeds it. The engine is not changed: a wrapper
around deepinfer_mac.model.flash_indexer_mlx.run_flash_indexer evaluates each call's result, times it and hashes the
returned key indices, per layer, and the block and tile scorers are counted where the engine calls them. Engram rows are zeros (as scripts/decode_speed.py stubs the table): no request
leaves this machine.

  DEEPINFER_DENSE_MODE=block [DEEPINFER_BLOCK_WIDE_REDUCE=1] python ds_index.py N --tokens 65536 --cache-gb 4 --repo <engine checkout>
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("--tokens", type=int, default=65536)
ap.add_argument("--chunk", type=int, default=4096)
ap.add_argument("--cache-gb", type=float, default=4.0)
ap.add_argument("--arm", default="")
ap.add_argument("--text-root", default="", help="folder whose *.md files, sorted by path, are the prompt (default: the engine checkout)")
ap.add_argument("--repo", default=str(Path(__file__).resolve().parent))
ap.add_argument("--no-reference", action="store_true", help="for a Mac without the PyTorch reference: real_check.py imports torch and the reference model, which only its reference side uses")
ap.add_argument("--engine-commit", default="", help="recorded as the engine's commit when the checkout is a plain copy")
a = ap.parse_args()

sys.argv = [sys.argv[0], str(a.n)]
sys.path[:0] = [a.repo, str(Path(a.repo) / "scripts")]
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from deepinfer_mac import store as S  # noqa: E402


class Store(S.ExpertStore):
    """real_check.py builds its store at import with 8 GiB; this gives it --cache-gb instead (one store, one slab)."""

    def __init__(self, root, budget_bytes, *args, **kw):
        super().__init__(root, int(a.cache_gb * (1 << 30)), *args, **kw)


S.ExpertStore = Store
if a.no_reference:
    import types

    class Absent(types.ModuleType):
        def __getattr__(self, name):  # real_check.py names torch.Tensor in an annotation at import
            if name.startswith("__"):
                raise AttributeError(name)
            return type(name, (), {})

    for _name in ("torch", "ref_kernels", "model"):
        sys.modules[_name] = Absent(_name)
import real_check as R  # noqa: E402

import deepinfer_mac  # noqa: E402

ENGINE = Path(deepinfer_mac.__file__).resolve().parent.parent
assert ENGINE == Path(a.repo).resolve(), f"deepinfer_mac was imported from {ENGINE}"
git = lambda *args: subprocess.run(["git", "-C", str(ENGINE), *args], capture_output=True, text=True).stdout.strip()
HEAD = a.engine_commit or git("rev-parse", "--short", "HEAD")
DIRTY = bool(git("status", "--porcelain", "--untracked-files=no")) if not a.engine_commit else None
from deepinfer_mac.engine import build_chat  # noqa: E402
from deepinfer_mac.model import flash_indexer_mlx as F  # noqa: E402

R.ENGRAM._fetch = lambda layer, row: np.zeros(256, np.float32)  # no request leaves this machine

root = Path(a.text_root or a.repo)
files = sorted(p for p in root.rglob("*.md") if ".venv" not in p.parts and ".git" not in p.parts)
text = "\n\n".join(p.read_text() for p in files)
ids = list(build_chat(R.ROOT, [{"role": "user", "content": text}])[0])[: a.tokens]
assert len(ids) == a.tokens, f"the text gives only {len(ids)} tokens"

ours = R.build_ours(a.n)
layer_of = {id(b.attn): i for i, b in enumerate(ours.layers)}
index = {}  # layer -> calls, seconds, rows, largest key count, sha256 over every returned index array
orig = F.run_flash_indexer


def run_flash_indexer(attn, q, w, visible, index_k, T, sh):
    mx.eval(q, w, visible, index_k)
    t0 = time.perf_counter()
    out = orig(attn, q, w, visible, index_k, T, sh)
    arrays = [x for x in (out if isinstance(out, tuple) else (out,)) if isinstance(x, mx.array)]
    mx.eval(*arrays)
    dt = time.perf_counter() - t0
    d = index.setdefault(layer_of[id(attn)], dict(calls=0, s=0.0, rows=0, keys=0, sha=hashlib.sha256()))
    d["calls"] += 1
    d["s"] += dt
    d["rows"] += int(q.shape[0])
    d["keys"] = max(d["keys"], int(T))
    for x in arrays:
        d["sha"].update(np.ascontiguousarray(np.array(x)).tobytes())
    return out


F.run_flash_indexer = run_flash_indexer

scorers = {}  # which scorer the engine's own flow reached, counted where it is called (module globals, looked up per call)


def counted(name, label):
    inner = getattr(F, name)

    def call(*args, **kw):
        key = label(*args, **kw)
        scorers[key] = scorers.get(key, 0) + 1
        return inner(*args, **kw)

    setattr(F, name, call)


counted("_score_blocks_kernel", lambda dense=False, aligned=False, wide=False: f"block kernel dense={int(dense)} aligned={int(aligned)} wide={int(wide)}")
counted("_dense_slc_scores", lambda q, w, keys, *args, **kw: "tiled")
env = {k: os.environ.get(k, "") for k in ("DEEPINFER_DENSE_MODE", "DEEPINFER_BLOCK_WIDE_REDUCE", "DEEPINFER_SIMD_UNROLL", "DEEPINFER_BLOCK_PRESCREEN")}
print(json.dumps(dict(kind="setup", arm=a.arm, engine_commit=HEAD, engine_modified=DIRTY, n_layers=a.n, tokens=len(ids), chunk=a.chunk, cache_gb=a.cache_gb,
                      env=env, text_files=len(files), device=mx.device_info().get("device_name"), memory_gb=round(mx.device_info()["memory_size"] / 1e9),
                      mlx=mx.__version__)), flush=True)

s0 = dict(R.STORE.stats)
st = ours.new_state()
t_start = time.time()
lg = None
for i in range(0, len(ids), a.chunk):
    lg = ours.forward(st, ids[i:i + a.chunk])
    mx.eval(lg)
t_end = time.time()
s1 = R.STORE.stats
out = np.array(lg.astype(mx.float32))
print(json.dumps(dict(
    kind="run", arm=a.arm, n_layers=a.n, tokens=len(ids), env=env, t_start=t_start, t_end=t_end, prefill_s=round(t_end - t_start, 2), tok_s=round(len(ids) / (t_end - t_start), 1),
    index={f"L{k:02d}": dict(calls=v["calls"], s=round(v["s"], 3), rows=v["rows"], keys=v["keys"], sha=v["sha"].hexdigest()[:16]) for k, v in sorted(index.items())},
    index_s=round(sum(v["s"] for v in index.values()), 3), scorer_calls=dict(sorted(scorers.items())),
    ssd_gb=round((s1["bytes"] - s0["bytes"]) / 1e9, 2), ssd_wait_s=round(s1["wait_s"] - s0["wait_s"], 2),
    argmax=int(out[-1].argmax()) if out.ndim > 1 else int(out.argmax()), logits_sha=hashlib.sha256(np.ascontiguousarray(out).tobytes()).hexdigest()[:16],
    finite=bool(np.isfinite(out).all()), peak_mlx_gib=round(mx.get_peak_memory() / (1 << 30), 2), swap_used_mb=subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split()[5],
)), flush=True)

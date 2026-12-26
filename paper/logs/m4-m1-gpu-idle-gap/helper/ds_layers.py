"""Layers 0..N-1 of DeepSeek-V4.1-Flash on the real converted weights, decoding a fixed text token by token.

Built with the repository's own first-N-layers setup (scripts/real_check.py, build_ours): real dense weights, real
expert files read from the SSD through ExpertStore, Engram rows range-read from the Hub. The layers' inputs depend
only on the tokens fed, so feeding a fixed text one token at a time is what these layers do when the full model
decodes that text. Nothing in the engine is changed.

  python ds_layers.py N --tokens 64 --cache-gb 8 --arm name [--gap-ms 200 --gap-every-s 3] [--prompt-tokens 0]

Prints one JSON line per pass: wall-clock start and end, ms per token, the compute thread's cycles and CPU time by
core type, the waits for Metal (np.array on a lazy MLX array inside deepinfer_mac.model.model), the expert store's
counters and a hash of the per-step argmax of the truncated model's logits.
"""
import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import median

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("--tokens", type=int, default=64)
ap.add_argument("--cache-gb", type=float, default=8.0)
ap.add_argument("--passes", type=int, default=3, help="the first pass also fetches the Engram rows; report the later ones")
ap.add_argument("--arm", default="")
ap.add_argument("--gap-ms", type=float, default=0.0, help="sleep this long between two tokens, at most once per --gap-every-s")
ap.add_argument("--gap-every-s", type=float, default=0.0)
ap.add_argument("--repo", default=str(Path(__file__).resolve().parent))
ap.add_argument("--no-reference", action="store_true", help="for a Mac without the PyTorch reference: real_check.py imports torch and the reference model, which only its reference side uses")
ap.add_argument("--spec-k", type=int, default=-1, help="MoE.SPEC_K (the engine's --spec-k); -1 leaves the default")
ap.add_argument("--keep-warm", default="", choices=("", "tick", "spin", "always"),
                help="tick, spin: route the model module's np.array through KeepWarm.array of PR #33 (--keep-warm-module); "
                     "always: a thread of this process that sleeps 20 us at a time for the whole run")
ap.add_argument("--keep-warm-module", default="", help="path of deepinfer_mac/cpu_warm.py of PR #33")
ap.add_argument("--engram-cache", default="", help="file that keeps the Engram rows fetched from the Hub between runs")
ap.add_argument("--engram-missing", default="error", choices=("fetch", "zeros", "error"),
                help="a row that is not in --engram-cache: range-read it from the Hub, use zeros (as scripts/decode_speed.py stubs the table), or stop")
a = ap.parse_args()

sys.argv = [sys.argv[0], str(a.n)]  # real_check reads N from argv at import
sys.path[:0] = [a.repo, str(Path(a.repo) / "scripts")]
from deepinfer_mac.convert import hf  # noqa: E402

hf.ENDPOINTS = ["https://huggingface.co", "https://huggingface.co"]  # Engram rows from Hugging Face only
import mlx.core as mx  # noqa: E402
import numpy  # noqa: E402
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
import subprocess  # noqa: E402

import deepinfer_mac  # noqa: E402

ENGINE = Path(deepinfer_mac.__file__).resolve().parent.parent
assert ENGINE == Path(a.repo).resolve(), f"deepinfer_mac was imported from {ENGINE}"
HEAD = subprocess.run(["git", "-C", str(ENGINE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
DIRTY = bool(subprocess.run(["git", "-C", str(ENGINE), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
from deepinfer_mac.model import model as M  # noqa: E402
from deepinfer_mac.engine import build_chat  # noqa: E402

waits = []
KW = None
if a.keep_warm == "always":
    import threading

    always_ticks = [0]

    def _always():
        while True:
            time.sleep(20e-6)
            always_ticks[0] += 1

    threading.Thread(target=_always, name="always-tick", daemon=True).start()
elif a.keep_warm:  # the helper of PR #33, loaded from its file: the engine checkout is not changed
    import importlib.util

    _spec = importlib.util.spec_from_file_location("cpu_warm", a.keep_warm_module)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    KW = _mod.KeepWarm(tick=a.keep_warm == "tick")


class NP:
    """numpy for the model module, with np.array timed: that call is where the compute thread waits for Metal."""

    def __getattr__(self, name):
        return getattr(numpy, name)

    @staticmethod
    def array(*args, **kw):
        if args and isinstance(args[0], mx.array):
            t = time.perf_counter()
            out = KW.array(args[0]) if KW is not None and len(args) == 1 and not kw else numpy.array(*args, **kw)
            waits.append((t, time.perf_counter()))
            return out
        return numpy.array(*args, **kw)


M.np = NP()


class Counts(ctypes.Structure):
    _fields_ = [("instructions", ctypes.c_uint64), ("cycles", ctypes.c_uint64), ("user", ctypes.c_uint64), ("system", ctypes.c_uint64)]


class Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


_lib = ctypes.CDLL("/usr/lib/system/libsystem_kernel.dylib")
_tb = Timebase()
_lib.mach_timebase_info(ctypes.byref(_tb))


def core_counts():
    buf = (Counts * 2)()
    _lib.thread_selfcounts(4, ctypes.byref(buf), ctypes.sizeof(buf))  # per performance level: P, E
    return [(b.cycles, (b.user + b.system) * _tb.numer / _tb.denom / 1e9) for b in buf]


PROMPT = "Explain how a binary search tree stores data and handles insertions, in five detailed paragraphs."
TEXT = ("A binary search tree is a data structure that keeps its keys in sorted order so that lookups, insertions and "
        "deletions can each be done by following a single path from the root. Every node holds one key and has at most "
        "two children. All keys in the left subtree of a node are smaller than the node's key, and all keys in the right "
        "subtree are larger. To insert a new key the tree compares it with the root, moves left or right, and repeats "
        "until it reaches an empty position, where the new node is attached as a leaf.")
ids = list(build_chat(R.ROOT, [{"role": "user", "content": PROMPT}])[0])
from tokenizers import Tokenizer  # noqa: E402

cont = Tokenizer.from_file(str(R.ROOT / "tokenizer.json")).encode(" " + TEXT, add_special_tokens=False).ids[: a.tokens]
t_build = time.time()
def engram_load():
    if a.engram_cache and Path(a.engram_cache).exists():
        z = numpy.load(a.engram_cache)
        for (layer, row), v in zip(z["keys"].tolist(), z["rows"]):
            R.ENGRAM.rows[(layer, row)] = v


def engram_save():
    if a.engram_cache:
        keys = sorted(R.ENGRAM.rows)
        numpy.savez(a.engram_cache, keys=numpy.array(keys, dtype=numpy.int64).reshape(-1, 2), rows=numpy.stack([R.ENGRAM.rows[k] for k in keys]))


engram_load()
engram_zero_rows = [0]


def engram_absent(layer, row):
    if a.engram_missing == "error":
        raise RuntimeError(f"Engram row {(layer, row)} is not in {a.engram_cache}")
    engram_zero_rows[0] += 1
    return numpy.zeros(256, numpy.float32)


if a.engram_missing != "fetch":
    R.ENGRAM._fetch = engram_absent  # no request leaves this machine
if a.spec_k >= 0:
    M.MoE.SPEC_K = a.spec_k
ours = R.build_ours(a.n)
print(json.dumps(dict(kind="setup", arm=a.arm, engine_commit=HEAD, engine_modified=DIRTY, n_layers=a.n, prompt_tokens=len(ids), decode_tokens=len(cont), cache_gb=a.cache_gb,
                      build_s=round(time.time() - t_build, 1), spec_k=M.MoE.SPEC_K, lookahead=M.MoE.LOOKAHEAD, overlap=M.MoE.OVERLAP,
                      mlx=mx.__version__, gap_ms=a.gap_ms, gap_every_s=a.gap_every_s, keep_warm=a.keep_warm,
                      device=mx.device_info().get("device_name"), memory_gb=round(mx.device_info()["memory_size"] / 1e9))), flush=True)

for p in range(a.passes):
    st = ours.new_state()
    t0 = time.time()
    lg = ours.forward(st, ids)
    mx.eval(lg)
    prefill_s = time.time() - t0
    s0 = dict(R.STORE.stats)
    del waits[:]
    c0 = core_counts()
    k0 = KW.ticks if KW is not None else always_ticks[0] if a.keep_warm == "always" else 0
    per, picks, gaps, last_gap = [], [], 0, time.perf_counter()
    t_start = time.time()
    for tok in cont:
        if a.gap_ms and time.perf_counter() - last_gap >= a.gap_every_s:
            time.sleep(a.gap_ms / 1e3)
            last_gap = time.perf_counter()
            gaps += 1
        t = time.perf_counter()
        lg = ours.forward(st, [tok])
        picks.append(int(numpy.argmax(numpy.array(lg[-1]))))
        per.append(time.perf_counter() - t)
    t_end = time.time()
    c1 = core_counts()
    s1 = R.STORE.stats
    (pc, ps), (ec, es) = [(y[0] - x[0], y[1] - x[1]) for x, y in zip(c0, c1)]
    real = sorted(e - b for b, e in waits)
    over = [w for w in real if w > 200e-6]
    n = len(cont)
    if p == 0 and a.engram_missing == "fetch":
        engram_save()
    print(json.dumps(dict(
        kind="pass", arm=a.arm, n_layers=a.n, index=p, t_start=t_start, t_end=t_end, prefill_s=round(prefill_s, 2),
        decode_s=round(sum(per), 4), gaps=gaps, ms_per_token=round(1e3 * sum(per) / n, 2), median_ms_per_token=round(1e3 * median(per), 2),
        ms_per_layer=round(1e3 * sum(per) / n / a.n, 3),
        p_ghz=round(pc / ps / 1e9, 3) if ps > 1e-3 else None, p_cpu_s=round(ps, 4), e_cpu_s=round(es, 4), e_ghz=round(ec / es / 1e9, 3) if es > 1e-3 else None,
        cpu_ms_per_token=round(1e3 * (ps + es) / n, 2),
        waits_per_token=round(len(real) / n, 2), waits_over_200us_per_token=round(len(over) / n, 2),
        wait_median_ms=round(1e3 * median(over), 3) if over else None, wait_total_s=round(sum(real), 3),
        experts_hit=s1["hits"] - s0["hits"], experts_missed=s1["misses"] - s0["misses"], prefetch_hits=s1.get("prefetch_hits", 0) - s0.get("prefetch_hits", 0),
        ssd_gb=round((s1["bytes"] - s0["bytes"]) / 1e9, 3), ssd_wait_s=round(s1["wait_s"] - s0["wait_s"], 3),
        keep_warm=a.keep_warm, helper_ticks=(KW.ticks - k0) if KW is not None else (always_ticks[0] - k0) if a.keep_warm == "always" else None,
        picks_sha=hashlib.sha1(json.dumps(picks).encode()).hexdigest()[:12], peak_mlx_gib=round(mx.get_peak_memory() / (1 << 30), 2),
    )), flush=True)

"""DEEPINFER_Q8_KEEP_HOLES on the real server: 16 Q8 requests, four finish early, four new ones take their rows.

    PYTHONPATH=.:scripts python q8_keep_holes_serving.py SLAB --cache 4        # one arm per process

The in-process HTTP app of `experiments/qwen_streamed_online.py` (`create_qwen_app`, streamed experts, `kv_bits=8`).
Sixteen requests arrive together; requests 2, 5, 8 and 11 stop after `--short-tokens`, the others after
`--long-tokens`. Each of the four is followed, when its response returns, by a new request of `--refill-tokens`.
The option is read from the environment as the engine reads it. One JSON line:

- `rebinds`: every `RollingKVState.rebind` of the exchange: rows kept and arriving, row capacity and time capacity
  before and after, retained-row bytes copied, seconds (GPU synchronized), and what `_q8_keep_holes_ok` answered;
- `seconds`, `generated_tokens`, `tok_s` of the exchange, per-request completion times and texts;
- the server's `contiguous_kv_copy_bytes` and `peak_contiguous_kv_bytes`, MLX peak memory, swap in use.
"""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import httpx
import mlx.core as mx

from deepinfer_mac.qwen_server import create_qwen_app, qwen

LEAVE = (2, 5, 8, 11)
FLAG = "DEEPINFER_Q8_KEEP_HOLES"


def prompt(i):
    return f"Count upward from {100 * i + 1}, one number after another, separated by spaces. Do not stop."


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used =")[1].split("M")[0])


rebinds, guard = [], []
real_rebind, real_ok = qwen.RollingKVState.rebind, qwen.RollingKVState._q8_keep_holes_ok


def traced_ok(self, kept_count, arriving_count, cap):
    answer = real_ok(self, kept_count, arriving_count, cap)
    guard.append(bool(answer))
    return answer


def traced_rebind(self, sources, positions, *, consume=()):
    before = dict(rows=self.capacity, time=self.max_cap, copied=self.retained_copy_bytes, asked=len(guard))
    mx.synchronize()
    start = perf_counter()
    order = real_rebind(self, sources, positions, consume=consume)
    mx.synchronize()
    rebinds.append(dict(kept=sum(isinstance(s, int) for s in sources), arriving=sum(not isinstance(s, int) for s in sources),
                        row_capacity=[before["rows"], self.capacity], time_capacity=[before["time"], self.max_cap],
                        copied_bytes=self.retained_copy_bytes - before["copied"], kv_bytes=self.nbytes(),
                        guard=guard[before["asked"]:], seconds=round(perf_counter() - start, 5)))
    return order


async def exchange(args):
    app = create_qwen_app(args.slab, args.cache, kv_bits=8)
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=None) as client:
        async def ask(i, count):
            response = await client.post("/v1/chat/completions", json={
                "messages": [dict(role="user", content=prompt(i))], "max_tokens": count})
            response.raise_for_status()
            body = response.json()
            choice = body["choices"][0]
            return dict(request=i, max_tokens=count, text=choice["message"]["content"], finish=choice["finish_reason"],
                        seconds=round(perf_counter() - start, 4), usage=body.get("usage"))

        async def first_then_refill(i):
            head = await ask(i, args.short_tokens)
            return head, await ask(16 + LEAVE.index(i), args.refill_tokens)

        start = perf_counter()
        await ask(99, 2)  # compile kernels
        backend = app.state.backend
        store = backend.model.store
        store.clear_cache()
        qwen.RollingKVState.rebind, qwen.RollingKVState._q8_keep_holes_ok = traced_rebind, traced_ok
        before, copied = store.stats.copy(), backend.contiguous_kv_copy_bytes
        swap = swap_used_mb()
        mx.reset_peak_memory()
        start = perf_counter()
        results = await asyncio.gather(*(first_then_refill(i) if i in LEAVE else ask(i, args.long_tokens) for i in range(16)))
        elapsed = perf_counter() - start
        stats = (await client.get("/stats")).json()
    flat = sorted((r for item in results for r in (item if isinstance(item, tuple) else (item,))), key=lambda r: r["request"])
    budget = sum(r["max_tokens"] for r in flat)
    server = Path(qwen.__file__)
    print(json.dumps(dict(
        keep_holes=os.environ.get(FLAG, ""), arm=args.arm, cache_gib=args.cache, chip=mx.device_info()["device_name"],
        memory_gib=mx.device_info()["memory_size"] / 2**30, macos=platform.mac_ver()[0], mlx=mx.__version__,
        engine_sha1=hashlib.sha1(server.read_bytes()).hexdigest()[:12],
        seconds=round(elapsed, 3), token_budget=budget, tok_s=round(budget / elapsed, 2),
        all_length=all(r["finish"] == "length" for r in flat), rebinds=rebinds, guard_answers=guard,
        contiguous_kv_copy_bytes=stats["scheduler"]["contiguous_kv_copy_bytes"] - copied,
        peak_contiguous_kv_bytes=stats["scheduler"]["peak_contiguous_kv_bytes"], max_rows=stats["scheduler"]["max_rows"],
        refills=stats["scheduler"]["refills"], mixed_steps=stats["scheduler"]["mixed_steps"],
        peak_mlx_bytes=mx.get_peak_memory(), swap_used_mb=[swap, swap_used_mb()],
        expert_bytes=store.stats["bytes"] - before["bytes"], expert_wait_s=round(store.stats["wait_s"] - before["wait_s"], 3),
        results=flat)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--cache", type=float, default=4.0)
    parser.add_argument("--short-tokens", type=int, default=8)
    parser.add_argument("--long-tokens", type=int, default=24)
    parser.add_argument("--refill-tokens", type=int, default=12)
    parser.add_argument("--arm", default="")
    args = parser.parse_args()
    args.slab = args.slab.expanduser()
    asyncio.run(exchange(args))

"""DEEPINFER_Q8_KEEP_HOLES over repeated 16 -> 12 -> 16 exchanges in one server process, then the final drain.

    PYTHONPATH=.:scripts python q8_keep_holes_repeat.py SLAB --cache 4 --exchanges 8        # one arm per process

A real loopback streaming HTTP server, as `experiments/qwen_resident_http_burst.py` runs one (`create_qwen_app`,
streamed experts, `kv_bits=8`). Sixteen requests arrive together in four groups of four. Group g stops after
`(g + 1) * period` tokens, so every `period` decode steps four rows leave (16 -> 12). Each of the four is followed,
when its response ends, by a replacement of `4 * period` tokens (12 -> 16), which leaves four exchanges later. After
`--exchanges` exchanges no replacement is sent and the wave drains (16 -> 12 -> 8 -> 4 -> 0). The option is read from
the environment as the engine reads it. One JSON line:

- `requests`: per request its arrival, first content chunk and end as the client sees them, and the server's
  `contiguous_kv_copy_bytes` when it arrived and when it ended;
- `first_token_s`: p50, p95 and max of first chunk minus arrival over the replacements;
- `rebinds`: every `RollingKVState.rebind`: time, rows kept and arriving, row and time capacity before and after,
  retained-row bytes copied, seconds (GPU synchronized), what `_q8_keep_holes_ok` answered;
- `copy_bytes`: the server's counter, and the rebind copies before the first departure, from there to the first
  token of the last replacement (the exchanges), and after it (the drain); `outside_rebind` is the rest of the
  counter (growth of the time capacity);
- `peak_contiguous_kv_bytes`, MLX peak memory in bytes, swap in use.
"""
import argparse
import asyncio
import hashlib
import json
import os
import platform
import socket
import subprocess
from pathlib import Path
from time import perf_counter

import httpx
import mlx.core as mx
import numpy as np
import uvicorn

from deepinfer_mac.qwen_server import create_qwen_app, qwen

FLAG = "DEEPINFER_Q8_KEEP_HOLES"


def prompt(i):
    return f"Count upward from {100 * i + 1}, one number after another, separated by spaces. Do not stop."


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(out.split("used =")[1].split("M")[0])


rebinds, guard = [], []
clock = [0.0]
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
    rebinds.append(dict(at_s=round(start - clock[0], 4),
                        kept=sum(isinstance(s, int) for s in sources), arriving=sum(not isinstance(s, int) for s in sources),
                        row_capacity=[before["rows"], self.capacity], time_capacity=[before["time"], self.max_cap],
                        copied_bytes=self.retained_copy_bytes - before["copied"], kv_bytes=self.nbytes(),
                        guard=guard[before["asked"]:], seconds=round(perf_counter() - start, 5)))
    return order


async def run(args):
    app = create_qwen_app(args.slab, args.cache, kv_bits=8)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(64)
        endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}"
        serve = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if serve.done():
                    await serve
                    raise RuntimeError("Qwen HTTP server exited before startup")
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=endpoint, timeout=None, trust_env=False) as client:
                backend = app.state.backend
                copied = lambda: backend.contiguous_kv_copy_bytes - base

                async def ask(i, count, kind):
                    arrival, first, finish, pieces = perf_counter() - clock[0], None, None, []
                    at_arrival = copied()
                    async with client.stream("POST", "/v1/chat/completions", json={
                            "messages": [dict(role="user", content=prompt(i))], "max_tokens": count, "stream": True}) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            choice = json.loads(line[6:])["choices"][0]
                            finish = choice["finish_reason"] or finish
                            if choice["delta"]["content"]:
                                if first is None:
                                    first = perf_counter() - clock[0]
                                pieces.append(choice["delta"]["content"])
                    return dict(request=i, kind=kind, max_tokens=count, arrival_s=round(arrival, 4),
                                first_s=None if first is None else round(first, 4), end_s=round(perf_counter() - clock[0], 4),
                                finish=finish, copied_at_arrival=at_arrival, copied_at_end=copied(), text="".join(pieces))

                async def chain(row):
                    group, out = row % 4, []
                    out.append(await ask(row, (group + 1) * args.period, "initial"))
                    exchange, generation = group + 1, 1          # the exchange at which this row's request has just ended
                    while exchange <= args.exchanges:
                        out.append(await ask(16 * generation + row, 4 * args.period, "replacement"))
                        out[-1]["exchange"] = exchange
                        exchange, generation = exchange + 4, generation + 1
                    return out

                base = 0
                clock[0] = perf_counter()
                await ask(999, 2, "warm")  # compile kernels
                store = backend.model.store
                store.clear_cache()
                qwen.RollingKVState.rebind, qwen.RollingKVState._q8_keep_holes_ok = traced_rebind, traced_ok
                before, base = store.stats.copy(), backend.contiguous_kv_copy_bytes
                swap = swap_used_mb()
                mx.reset_peak_memory()
                clock[0] = perf_counter()
                chains = await asyncio.gather(*(chain(row) for row in range(16)))
                elapsed = perf_counter() - clock[0]
                stats = (await client.get("/stats")).json()
        finally:
            server.should_exit = True
            await serve
    flat = sorted((r for c in chains for r in c), key=lambda r: r["arrival_s"])
    repl = [r for r in flat if r["kind"] == "replacement"]
    waits = np.array([r["first_s"] - r["arrival_s"] for r in repl])
    total = stats["scheduler"]["contiguous_kv_copy_bytes"] - base
    first_end = min(r["end_s"] for r in flat if r["kind"] == "initial")
    last_first = max((r["first_s"] for r in repl), default=first_end)
    phase = lambda lo, hi: sum(b["copied_bytes"] for b in rebinds if lo <= b["at_s"] < hi)
    in_rebinds = sum(b["copied_bytes"] for b in rebinds)
    budget = sum(r["max_tokens"] for r in flat)
    print(json.dumps(dict(
        keep_holes=os.environ.get(FLAG, ""), arm=args.arm, cache_gib=args.cache, exchanges=args.exchanges, period=args.period,
        chip=mx.device_info()["device_name"], memory_gib=mx.device_info()["memory_size"] / 2**30, macos=platform.mac_ver()[0],
        mlx=mx.__version__, engine_sha1=hashlib.sha1(Path(qwen.__file__).read_bytes()).hexdigest()[:12],
        seconds=round(elapsed, 3), token_budget=budget, tok_s=round(budget / elapsed, 2),
        all_length=all(r["finish"] == "length" for r in flat), replacements=len(repl),
        first_token_s=dict(p50=round(float(np.percentile(waits, 50)), 4), p95=round(float(np.percentile(waits, 95)), 4),
                           max=round(float(waits.max()), 4), mean=round(float(waits.mean()), 4)) if len(waits) else None,
        copy_bytes=dict(total=total, before_first_departure=phase(-1, first_end), exchanges=phase(first_end, last_first),
                        drain=phase(last_first, float("inf")), outside_rebind=total - in_rebinds),
        guard_answers=guard,
        peak_contiguous_kv_bytes=stats["scheduler"]["peak_contiguous_kv_bytes"], max_rows=stats["scheduler"]["max_rows"],
        refills=stats["scheduler"]["refills"], mixed_steps=stats["scheduler"]["mixed_steps"],
        peak_mlx_bytes=mx.get_peak_memory(), swap_used_mb=[swap, swap_used_mb()],
        expert_bytes=store.stats["bytes"] - before["bytes"], expert_wait_s=round(store.stats["wait_s"] - before["wait_s"], 3),
        rebinds=rebinds, requests=flat)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--cache", type=float, default=4.0)
    parser.add_argument("--exchanges", type=int, default=8, help="16 -> 12 -> 16 exchanges before the drain")
    parser.add_argument("--period", type=int, default=32, help="decode steps between exchanges; requests take up to 4 * period tokens")
    parser.add_argument("--arm", default="")
    args = parser.parse_args()
    args.slab = args.slab.expanduser()
    asyncio.run(run(args))

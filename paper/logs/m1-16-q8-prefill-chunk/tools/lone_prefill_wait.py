"""How long a short request waits when it arrives while a lone streamed Q8 prompt is in prefill.

    python lone_prefill_wait.py SLAB --cache 4 --rows 640 [--prefill-chunk 256] [--arrive-at-token 2048]

Run from the repo's `experiments/` folder, one process per arm. A long prompt (`qwen_shared_document_ab.workload`,
`--rows` lines) goes through `RollingBatch`, the worker the HTTP server gives every request, one `advance` call
after another as the server's dispatch loop makes them. A short request ("Hello!") arrives just after the call
begins whose chunk starts at token `--arrive-at-token` of the long prompt: the worst case, since the worker takes new
requests only between calls. It is handed to the next call. One JSON line per run:

- `chunk_in_flight_s`: the call the short request waits for, and `chunk_in_flight_tokens`, its tokens;
- `short_first_s`: from arrival to the short request's first token; `short_done_s`: to its last;
- `long_first_s`: the long request's time to first token;
- `calls`: start, length, prefill tokens and decode rows of every call; the token IDs of both requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

from entry_mac_sweep import Guard, sh, system_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slab", type=Path)
    parser.add_argument("--cache", type=float, default=4.0)
    parser.add_argument("--rows", type=int, default=640)
    parser.add_argument("--kv-bits", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=None)
    parser.add_argument("--compact-rows", type=int, default=16)
    parser.add_argument("--arrive-at-token", type=int, default=2048)
    parser.add_argument("--long-tokens", type=int, default=16)
    parser.add_argument("--short-tokens", type=int, default=8)
    parser.add_argument("--no-arrival", action="store_true", help="the long request alone")
    parser.add_argument("--arm", default="")
    parser.add_argument("--swap-limit-mb", type=float, default=1024)
    args = parser.parse_args()

    import mlx.core as mx

    from deepinfer_mac.qwen_server import Backend, Chat, RollingBatch, Row, qwen as q
    from qwen_shared_document_ab import workload

    def emit(record):
        print(json.dumps(record), flush=True)

    slab = args.slab.expanduser()
    q.flush_apfs_vnode_ubc(slab / "experts")
    arm = dict(arm=args.arm, cache_gib=args.cache, kv_bits=args.kv_bits, rows=args.rows, prefill_chunk=args.prefill_chunk,
               compact_rows=args.compact_rows, arrive_at_token=None if args.no_arrival else args.arrive_at_token)
    guard = Guard(args.swap_limit_mb, 3600, emit)
    guard.context = arm
    guard.start()
    mx.set_cache_limit(128 << 20)
    backend = Backend(slab, args.cache, 0, None, kv_bits=args.kv_bits, prefill_chunk=args.prefill_chunk)
    limit = max(2048, 32 * args.compact_rows)  # as create_qwen_app builds the worker
    emitted = {0: [], 1: []}
    row_emit = Row.emit

    def capture_emit(self, row, token, b, events):
        if row in emitted and started:
            emitted[row].append((time.perf_counter(), int(token)))
        return row_emit(self, row, token, b, events)

    started = False
    Row.emit = capture_emit
    try:
        hello = Chat(messages=[dict(role="user", content="Hello!")], max_tokens=args.short_tokens)
        list(backend.generate(Chat(messages=[dict(role="user", content="Hello!")], max_tokens=2)))  # compile kernels
        texts, _ = workload(args.rows, "copy", 4)
        long_chat = Chat(messages=[dict(role="user", content=texts[0])], max_tokens=args.long_tokens)
        prompt_tokens, short_tokens = len(backend.encode(long_chat)[1]), len(backend.encode(hello)[1])
        backend.model.store.clear_cache()
        import deepinfer_mac.qwen_server as server

        emit(dict(kind="arm", **arm, streamed_prefill_limit=limit, resident=backend.resident, prompt_tokens=prompt_tokens,
                  short_prompt_tokens=short_tokens, chip=sh("sysctl", "-n", "machdep.cpu.brand_string"),
                  memory_bytes=int(sh("sysctl", "-n", "hw.memsize")), macos=platform.mac_ver()[0], mlx=mx.__version__,
                  server_sha1=hashlib.sha1(Path(server.__file__).read_bytes()).hexdigest()[:12],
                  power=sh("pmset", "-g", "batt").splitlines()[0], **system_snapshot()))
        batch = RollingBatch(backend, not backend.resident, streamed_prefill_limit=limit)
        additions, calls, arrived, admitted, in_flight = [(0, long_chat)], [], None, None, None
        started = True
        start = time.perf_counter()
        try:
            while additions or batch.rows or batch.prefills:
                state = batch.prefills.get(0)
                cursor = state.cursor if state is not None and state.suffix is not None else None
                begin = time.perf_counter()
                if arrived is not None and admitted is None:
                    additions, admitted = additions + [(1, hello)], begin
                elif arrived is None and not args.no_arrival and cursor is not None and cursor >= args.arrive_at_token:
                    arrived, in_flight = begin, len(calls)
                decoding = len(batch.rows)
                batch.advance(additions, [], None, None)
                end = time.perf_counter()
                after = batch.prefills.get(0)
                done = prompt_tokens if after is None or after.suffix is None else after.cursor
                calls.append(dict(start_s=round(begin - start, 4), s=round(end - begin, 4), long_cursor_before=cursor,
                                  long_tokens=None if cursor is None and calls else done - (cursor or 0),
                                  decode_rows=decoding, admits_short=admitted == begin))
                additions = []
        finally:
            batch.close()
        first = {row: seq[0][0] if seq else None for row, seq in emitted.items()}
        emit(dict(kind="run", **arm, prompt_tokens=prompt_tokens, short_prompt_tokens=short_tokens,
                  arrived_s=None if arrived is None else arrived - start,
                  chunk_in_flight_s=None if in_flight is None else calls[in_flight]["s"],
                  chunk_in_flight_tokens=None if in_flight is None else calls[in_flight]["long_tokens"],
                  short_first_s=None if arrived is None or first[1] is None else first[1] - arrived,
                  short_done_s=None if arrived is None or not emitted[1] else emitted[1][-1][0] - arrived,
                  long_first_s=None if first[0] is None else first[0] - start,
                  complete_s=time.perf_counter() - start, calls=calls,
                  long_tokens=[t for _, t in emitted[0]], short_tokens=[t for _, t in emitted[1]],
                  peak_mlx_bytes=mx.get_peak_memory(), store={k: v for k, v in backend.model.store.stats.items() if isinstance(v, (int, float))},
                  **system_snapshot()))
    finally:
        Row.emit = row_emit
        backend.model.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Table of lone_prefill_wait.py's runs:  python tables.py [wait.jsonl]"""
import json
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "wait.jsonl")
rows = [json.loads(l) for l in open(path) if l.startswith("{")]
runs = [r for r in rows if r["kind"] == "run"]
arm = next(r for r in rows if r["kind"] == "arm")
print(f"{arm['chip']}, {arm['memory_bytes'] / 2**30:.0f} GiB, macOS {arm['macos']}, MLX {arm['mlx']}, `qwen_server.py` {arm['server_sha1']}; "
      f"Q8, expert cache {arm['cache_gib']:g} GiB, a {arm['prompt_tokens']:,}-token prompt, `--compact-rows {arm['compact_rows']}`; "
      f"the short request ({arm['short_prompt_tokens']} prompt tokens, {len(runs[0]['short_tokens'])} new tokens) arrives just after the call "
      f"whose chunk starts at token {arm['arrive_at_token']:,} has begun.\n")
print("| `--prefill-chunk` | short request | chunk in flight when it arrives: tokens | s it waits for that chunk | its first token, s after arrival "
      "| its last token, s after arrival | long request: first token s | calls to `advance` | swap growth MB |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
swap0 = {id(r): None for r in runs}
arms = {r["arm"]: r for r in rows if r["kind"] == "arm"}
prev_swap = None
for r in rows:
    if r["kind"] == "arm":
        prev_swap = r["swap_used_mb"]
        continue
    f = lambda k: "–" if r.get(k) is None else f"{r[k]:.1f}"
    chunk = "not set" if r["prefill_chunk"] is None else str(r["prefill_chunk"])
    arrives = r.get("arrived_s") is not None
    print(f"| {chunk} | {'arrives' if arrives else 'none'} | {r['chunk_in_flight_tokens'] if arrives else '–'} | {f('chunk_in_flight_s') if arrives else '–'} | "
          f"{f('short_first_s')} | {f('short_done_s')} | {r['long_first_s']:.1f} | {len(r['calls'])} | {r['swap_used_mb'] - prev_swap:.0f} |")
tok = {}
for r in runs:
    tok.setdefault("long", set()).add(tuple(r["long_tokens"]))
    if r.get("short_tokens"):
        tok.setdefault("short", set()).add(tuple(r["short_tokens"]))
print(f"\nDistinct outputs over the {len(runs)} runs: long request {len(tok['long'])}, short request {len(tok.get('short', []))}.")

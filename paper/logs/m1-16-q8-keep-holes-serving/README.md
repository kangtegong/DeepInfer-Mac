# M1 16 GiB: `DEEPINFER_Q8_KEEP_HOLES=1` in a served 16 → 12 → 16 exchange

MacBook Pro M1 (MacBookPro17,1, fan), 16 GiB, macOS 15.6.1, MLX 0.33.0, `main` at `4f81793`, Qwen3-30B-A3B slab
(experts streamed from the SSD, 4 GiB expert cache), `--kv-bits 8`, AC power, December 28, 2026.

## What ran

`tools/q8_keep_holes_serving.py` starts the HTTP app in-process (`create_qwen_app`, as
`experiments/qwen_streamed_online.py` does) and sends 16 chat requests at once, which the server runs as one
16-row wave. Requests 2, 5, 8 and 11 have a smaller token budget; when each returns, a new request is sent and
takes a row of the wave. The script wraps `RollingKVState.rebind` and `_q8_keep_holes_ok` to log every rebind
(rows kept and arriving, row and time capacity, bytes copied, seconds with the GPU synchronized, the guard's
answer) and reads the server's `contiguous_kv_copy_bytes` and `peak_contiguous_kv_bytes`. One process per arm;
order unset, 1, 1, unset.

## Result

| token budgets (long / short / refill) | `DEEPINFER_Q8_KEEP_HOLES` | tok/s | rows leave (16 → 12): MB copied | refill (12 → 16): MB copied | later departures: MB copied | all KV copies of the exchange, MB |
|---|---|---|---:|---:|---:|---:|
| 24 / 8 / 12 | unset | 15.53, 15.37 | 26.8 | 28.1 | 0 | 56.6 |
| 24 / 8 / 12 | 1 | 15.46, 15.66 | 0 | 0 | 33.7 | 35.5 |
| 128 / 48 / 64 | unset | 25.27, 25.18 | 53.3 | 54.6 | 0 | 267.7 |
| 128 / 48 / 64 | 1 | 25.30, 25.46 | 0 | 0 | 97.0 | 256.7 |

- With the option the guard says yes when the four rows leave, in every run, and nothing is copied. The four new
  requests then take the four inactive rows, also without a copy (the rows are one run again, so the guard is
  not consulted there). Unset, the same two rebinds copy 54.9 MB (64-step KV) and 107.9 MB (128-step KV), in
  53–160 ms against 17–19 ms with the option.
- When the wave drains, the option copies once where the default copies nothing. After the four refills have
  left (third yes), the next departure leaves 11 of 16 rows live in more than four runs, under the guard's 75 %
  occupancy, so the rows are compacted (33.7 MB; 97.0 MB at a 192-step KV). In the default path the
  compaction at the first departure left the surviving rows contiguous, so the later departures leave at most
  two runs and copy nothing.
- Over the whole exchange the option copies 37 % fewer KV bytes with the short budgets and 4 % fewer with the
  long ones (of the long totals, 158.0 MB is the KV growing in time from 64 to 192 steps, outside `rebind` and
  the same in both arms). The rate does not differ beyond the spread of an arm's two runs (15.4–15.7 and 25.2–25.5 tok/s): all rebinds
  of a run take 0.1–0.25 s of a 24 s or 78 s exchange.
- `peak_contiguous_kv_bytes` is the same in both arms (56.6 MB, 169.9 MB). MLX peak memory is the same in the four
  short runs (5,384,083,268 B) and 7.09 MB higher with the option in the long runs: 5,447,950,564 B in both runs
  against 5,440,865,272 and 5,440,848,968 B (all four print as 5.07 GiB; corrected December 28, an earlier revision
  called them the same). Swap in use did not change, and the 20 responses of a run have the same text in all four
  runs of a budget.

## Files

- `serve.jsonl`, `run.log`: budgets 24 / 8 / 12. `serve-long.jsonl`, `run-long.log`: budgets 128 / 48 / 64, the
  largest the server's compact wave admits. One JSON line per run with every rebind.
- `tables.py` prints `tables.md` (per run: seconds, tok/s, guard answers, bytes and milliseconds per phase).
- `tools/`: the script, and the two shell scripts as they ran on an export of `4f81793`.

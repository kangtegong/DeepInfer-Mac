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

## Repeated exchanges in one process (December 28, asked for in the review of the first runs)

`tools/q8_keep_holes_repeat.py` serves over loopback HTTP with streamed responses, as
`experiments/qwen_resident_http_burst.py` does, so first tokens are timed by the client. Sixteen requests arrive
together in four interleaved groups (request i is in group i mod 4) with budgets of 32, 64, 96 and 128 tokens, so
four rows leave every 32 decode steps. Each of the first 32 departures is followed by a replacement of 128 tokens,
which makes eight 16 → 12 → 16 exchanges, and then the wave drains 16 → 12 → 8 → 4 → 0. One process per arm, order
unset, 1, 1, unset. Same machine, slab, 4 GiB cache and export of `4f81793` as above.

| run | `DEEPINFER_Q8_KEEP_HOLES` | all KV copies | first token after arrival, 32 replacements: p50 | p95 | max | tok/s |
|---:|---|---:|---:|---:|---:|---:|
| 1 | unset | 475,987,968 B | 3.45 s | 3.61 s | 3.88 s | 24.58 |
| 2 | 1 | 218,308,608 B | 3.45 s | 3.60 s | 3.90 s | 24.62 |
| 3 | 1 | 218,308,608 B | 3.39 s | 3.42 s | 3.89 s | 25.18 |
| 4 | unset | 475,987,968 B | 3.45 s | 3.63 s | 3.93 s | 24.78 |

MB copied, by exchange (the same in both runs of an arm):

| `DEEPINFER_Q8_KEEP_HOLES` | start | 1 | 2 | 3 | 4 | 5 to 8 | drain | time capacity 128 → 192, between rebinds | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unset | 1.8 | 96.7 | 0 | 129.0 | 128.7 | 0 | 28.5 | 91.3 | 476.0 |
| 1 | 1.8 | 96.7 | 0 | 0 | 0 | 0 | 28.5 | 91.3 | 218.3 |

- The option copies 257.7 MB less (54 %), all of it in exchanges 3 and 4, and none of it comes back: the drain
  copies the same 28.5 MB in both arms, one compaction when 4 of 16 rows are left.
- The saving does not repeat with every exchange. `rebind` compacts for fragmentation only when the occupied slots
  form more than four runs, and four departures give five runs only when the four free slots are apart from each
  other and from both ends. That is the case at exchanges 3 and 4 (free slots 1, 4, 7, 10, then 1, 3, 5, 7 unset
  and 2, 5, 8, 11 with the option). Unset, each of the two compactions keeps slot order and appends the
  replacements, so afterwards every group of four replacements sits in four adjacent slots and its departure leaves
  one or two runs: exchanges 5 to 8 copy nothing. With the option the interleaved layout stays, exchanges 7 and 8
  have five runs again, and the guard says yes every time it is asked (8 of 8), so nothing is copied there either.
- Exchange 1 copies 96.7 MB in both arms. The time capacity grows from 64 to 128 at the step the first row leaves
  (52.6 MB, the arena shrinks to 15 rows), so the replacements do not fit and the arena grows again (44.1 MB).
  `rebind` compacts on a time-capacity change before the guard is reached. Exchange 2 has four runs because slot 0
  is one of the free slots.
- First tokens do not come sooner. A replacement gets its first token at the rebind that binds it, 3.3–3.9 s after
  it arrives, once the four new prompts are prefilled. The four rebinds the option avoids take 26–48 ms each
  (all rebinds of a run: 0.43 and 0.46 s unset, 0.33 s with the option). p95 is 3.61 and 3.63 s unset, 3.60 and
  3.42 s with the option. Run 2, with the option, is within 0.03 s of both unset runs, and run 3 is the fastest run
  as a whole (25.18 tok/s against 24.58–24.78).
- `slot_replay.py` applies the slot rules of `rebind` to the logged arrivals and departures without a model. It
  matches all 30 rebinds of each run (row capacity after it, whether the guard was asked and its answer, copied or
  not) and prints the runs and free slots per exchange (`slot-replay.txt`).
- `peak_contiguous_kv_bytes` is 169,869,312 B in all four runs. MLX peak memory is 5,418,778,280 B in both runs
  with the option, 5,418,778,292 and 5,420,797,088 B unset. Swap in use did not change, and the 48 responses have
  the same text in all four runs.

## Files

- `serve.jsonl`, `run.log`: budgets 24 / 8 / 12. `serve-long.jsonl`, `run-long.log`: budgets 128 / 48 / 64, the
  largest the server's compact wave admits. One JSON line per run with every rebind.
- `tables.py` prints `tables.md` (per run: seconds, tok/s, guard answers, bytes and milliseconds per phase).
- `repeat.jsonl`, `run-repeat.log`: the repeated exchanges, one JSON line per run with every rebind and every request
  (arrival, first token, end). `tables_repeat.py` prints `tables-repeat.md`, `slot_replay.py` prints `slot-replay.txt`.
- `tools/`: the scripts, and the shell scripts as they ran on an export of `4f81793`.

# M1 16 GiB: whole-board power with `DEEPINFER_KEEP_WARM` unset, `1` and `spin`

MacBook Pro 13" (MacBookPro17,1), Apple M1 (4P+4E, 8-core GPU), 16 GiB, internal 1 TB SSD, macOS 15.6.1, MLX 0.33.0.
The code is the branch of PR #33 (`e7f636a`, on `cfabcb3`). AC power, lid open with display sleep off, launched over ssh,
2026-12-25 18:52 to 19:51. This chassis has a fan.

    runs/           p1-off.jsonl ... p2-spin.jsonl   one JSON line per request, with per-token intervals and token IDs
    telemetry-p*.jsonl   scripts/sys_telemetry.py (unchanged, from cfabcb3), one sample every 5 s through each pass
    p1.log, p2.log       time, swap in use, load average, power source, lid state and the busiest process at each step
    background.tsv       CPU % by `ps` every 10 s: this run, the two macOS daemons that were busy beside it, and
                         the busiest other process (its name left out)
    tools/kw_power.py    one arm: a fresh process, the six Tier 2 prompts back to back, wall-clock stamps per request
    tools/kwpower.sh     one pass: the telemetry logger, 150 s idle, then the arms in the given order
    make_tables.py       prints the tables from these files  -> tables.md

## Method

One arm is one fresh process with `DEEPINFER_KEEP_WARM` set to `0`, `1` or `spin`, a 9 GiB expert cache, and the six
prompts of `experiments/qwen_ssd_decode_ab.py` at 256 tokens each through its `replay`. The expert cache is kept
across the requests of an arm, as a server that stays up keeps it. The first round of six fills the cache and is not
counted. After it the same six prompts repeat in the same order until 300 s have passed, and the request in flight
finishes. Pass 1 runs off, read, spin; pass 2 runs spin, read, off.

Power is the PMU's whole-board figure that `scripts/sys_telemetry.py` reads from `AppleSmartBattery`
(`PowerTelemetryData`: `AccumulatedSystemLoad` over `SystemLoadAccumulatorCount`). The pair advances about once a
minute, so each difference of two successive updates is a one-minute mean. A mean counts for an arm when the whole
minute lies inside the arm's timed phase. Joules per token is the mean of those watts divided by generated tokens per
wall-clock second of the timed phase, so it includes the time to the first token of each request. The idle board is
the same figure for the minute of the 150 s pause before the first arm of each pass.

`compute thread GHz on P cores` is cycles over CPU seconds of the thread that runs the model, from
`thread_selfcounts`. `busy cores, whole process` is the process's CPU seconds over wall-clock seconds, every thread
included.

## What is not controlled

- Whole-board power includes the display (lid open, display sleep off) and everything else macOS was doing. A Spotlight daemon
  (`spotlightknowledged`) used about one core at background priority through both passes; `background.tsv` and the
  last table of `tables.md` show it per arm. It did not hold the performance cores' clock up: with
  `DEEPINFER_KEEP_WARM` unset the compute thread stays near 1.3 GHz (the PR reports 1.4 GHz for that state).
- One machine, one cache size, one request shape. The PR's throughput tables clear the expert cache before every
  request and generate 64 tokens; these runs keep the cache and generate 256, so the tok/s here are not those rows.
- The PMU figure is a one-minute mean, so power during the first token and during decode is not separated.
- The first one-minute mean of the pass 1 `off` arm is 9.3 W; its other seven are 6.9 to 7.7 W. `mediaanalysisd` was
  active at the start and end of that arm. The `off` figure is 7.9 W in pass 1 and 7.1 W in pass 2, so the energy
  per token of `off` is known less well (1.11 and 0.99 J) than that of `read` (1.13 and 1.13 J).
- The chassis temperature is the battery sensor's. Fan speed is not recorded.

# M1 16 GiB: Tier 1 and the keep-warm bench

MacBook Pro 13" (MacBookPro17,1), Apple M1 (4P+4E, 8-core GPU), 16 GiB, internal 1 TB SSD, macOS 15.6.1, MLX 0.33.0,
DeepInfer-Mac at `cfabcb3`. AC power, lid open, launched over ssh, 2026-12-25. This chassis has a fan.

    tier1/      experiments/dosa_captured_ab.py, the unchanged Tier 1 command of issue #2, two runs
                tier1-r1.jsonl, tier1-r2.jsonl   one JSON line per capture and arm, with every trial
                run-r1.log, run-r2.log           time, load average, power source and the CPU share of mediaanalysisd
    keepwarm/   scripts/bench_keepwarm_vs_slack.py
                kw-r1.json, kw-r2.json           the unchanged script, both regimes (34 cycles per arm in regime 2),
                                                 with scripts/sys_telemetry.py logging beside it
                kw-r3.json                       the unchanged script again, with no logger beside it
                kw-long.json                     regime 2 only, 200 cycles per arm, through tools/kw_long.py, logger beside it
                kw-*.log                         the script's terminal output
                telemetry-*.jsonl                scripts/sys_telemetry.py, one sample every 5 s
                run.log, run-long.log            time, swap in use, load average, power source, lid state and the CPU share
                                                 of mediaanalysisd around each run
    tools/      the scripts that launched the runs; kw_long.py imports the upstream module and calls
                run_sustained_fanless_stage_regime(cycles=200) unchanged
    make_tables.py  prints the tables from these files  -> tables.md

Order and times: Tier 1 run 1 17:24, kw-r1 17:28, kw-r2 17:38, Tier 1 run 2 17:45, kw-long 17:50 to 18:13, kw-r3 18:17
after a four-minute pause. Each keep-warm run starts with the script's own cooling pause.

Notes on the raw files:

- The `device` field in `kw-r1.json`, `kw-r2.json` and `kw-r3.json` says "Apple M4 MacBook Air (24 GB, fanless
  chassis)", and the regime 2 banner in the logs says the same. That string is hard-coded in the script. These runs are
  on the M1 above.
- The script's regime 2 summary numbers are means over cycles. On this machine the bursts land on two levels, about
  1.53 to 1.56 s and about 1.68 s, in both arms, and how many land on each differs from run to run. A burst that follows
  one of the script's own telemetry samples (two `ioreg` calls, after every second cycle) is on the slow level in 134
  of 302 cases, a burst that does not in 46 of 294. `kw-r3` shows the same without the external logger. I have not
  found what selects the level. In the rest arm of the 200-cycle run the slow level appears mostly in the second half
  (42 of 100 bursts against 3 of 100), where the one-minute power means are also about 1 W higher. `make_tables.py`
  prints the two groups separately. The published M4 trace (`paper/logs/keepwarm_vs_slack_m4.json`) has one level.
- `PowerTelemetryData` advances about once a minute, so whole-board power is given as one-minute means inside each arm.
  Only the 200-cycle run has arms long enough for more than one such mean.
- The chassis temperature is the battery sensor's. Fan speed is not recorded (it needs root here).
- macOS's `mediaanalysisd` was running at background priority through the Tier 1 runs, `kw-r1`, `kw-r2` and most of
  `kw-long` (0.8 to 1.8 cores at the start and end of each). It was idle at the start and end of `kw-r3`.
- A Spotlight daemon (`spotlightknowledged`) started at about 18:08, during the keep-warm arm of `kw-long`, and used
  about 0.6 core on average over its first 45 minutes. It may have been busy during the rest of `kw-long` and during
  `kw-r3`. The logs of these runs recorded only `mediaanalysisd`; I saw the daemon at 18:52.
- Swap in use was 643.19M before the first run and 579.19M after the last. It did not grow during any run. The first
  Tier 1 log has a formatting slip in its swap field; the neighbouring logs give the value.
- In the `.log` files the home directory is written as `~`.
- `make_tables.py` reads the published M4 log from `../keepwarm_vs_slack_m4.json` for its first keep-warm table, so it
  expects this folder under `paper/logs/`.

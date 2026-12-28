# Pacing a base M4 with one 200 ms GPU idle per period

Raw data for `PIPE_GPU_IDLE_GAP_MS`. `python paper/logs/gpu-idle-gap-pacing-1229/summary.py`, run from the repository root, recomputes every number below.

M4 MacBook Pro (14-inch, fan, 24 GB) and M1 MacBook Pro (13-inch, fan, 16 GiB), Wi-Fi between them, MLX 0.33.0, AC power, December 29, 02:15 to 05:48. The engine is `gpu-idle-gap-pacing-pr` at `60deef9`. The runs were made before its default period went from 3 s to 10 s, nothing else in the engine changed. The gap is on the M4 only. The arms alternate, `runs.json` has the order. macOS photo analysis and Spotlight were running on both Macs during most of the night. The three M4-alone runs without the gap that had them in the background gave 62.8, 62.8 and 63.2 tok/s, the one without them 63.2.

## Qwen3-30B-A3B, 256 rows, 0.6 GiB slab

p99 is the time between two tokens of one row, over the second half of each run, sleep included.

| setting | gap | runs | tok/s | p99, s | M4 stage, s | of which gap, s |
|---|---|---:|---:|---:|---:|---:|
| M4 alone, 128 steps | off | 4 | 63.00 ± 0.24 | 4.93 | | |
| | once per 3 s | 3 | 69.05 ± 0.50 | 5.03 | | 0.210 |
| | once per 10 s | 3 | 71.73 ± 0.47 | 5.33 | | 0.069 |
| M4 alone, 4 steps | off | 7 | 90.66 ± 0.09 | 2.90 | | |
| | once per 3 s | 5 | 89.01 ± 0.06 | 3.04 | | 0.106 |
| | once per 10 s | 3 | 86.1, 90.5, 90.7 | 2.95 | | 0 |
| M4 + M1, 31 / 17 layers, 2 × 64 steps | off | 5 | 109.16 ± 2.46 | 5.59 | 2.405 | |
| | once per 3 s | 3 | 120.37 ± 1.34 | 4.90 | 2.073 | 0.083 |
| | once per 10 s | 3 | 124.02 ± 0.24 | 5.03 | 2.054 | 0.035 |
| M4 + M1, 29 / 19 layers, 2 × 64 steps | off | 5 | 120.19 ± 1.78 | 5.14 | 2.040 | |
| | once per 3 s | 3 | 124.71 ± 2.03 | 5.35 | 1.921 | 0.019 |
| | once per 10 s | 3 | 124.31 ± 0.53 | 5.08 | 1.852 | 0.012 |

With the 10 s period the fourth step starts less than 9 s in, so no gap came due.

M4 alone, steps 9 to 127:

| gap | step p50 / p95 / p99, s | GPU MHz | GPU on | GPU W | blocked on reads, s per step | J per token, CPU + GPU + DRAM |
|---|---|---:|---:|---:|---:|---:|
| off | 4.06 / 4.69 / 4.92 | 875 | 83% | 3.06 | 1.47 | 0.096 |
| once per 3 s | 3.67 / 4.50 / 5.07 | 1392 | 65% | 4.00 | 1.85 | 0.095 |
| once per 10 s | 3.55 / 4.26 / 5.13 | 1378 | 67% | 4.18 | 1.83 | 0.097 |

Steps on the M4 alone take longer than 3 s, so the 3 s period sleeps before nearly every one of them. The 10 s period sleeps before about one in three.

The slowest 2% of the steps with the 10 s period are of two kinds. Three of the seven ran at 580 to 840 MHz, because the clock had dropped before the next gap. The other four waited about 3 s on reads, against 1.8 s in the median step.

## Stage planner

`stage_s` carries the sleep, so `plan_next_start_stages` sees it. From the 31 / 17 runs:

| gap | split for the next start | predicted slowest stage, s |
|---|---|---|
| off | 27 / 21 in four runs, 28 / 20 in one | 2.04 to 2.18 |
| once per 10 s | 29 / 19 in all three | 1.90 to 1.98 |

The 29 / 19 runs with the 10 s period measured 2.01 to 2.03 s.

## DeepSeek-V4.1-Flash, whole model

M4 alone, one request, 120 tokens, 3 GiB expert cache, sleeping between tokens once per 3 s from outside the engine. No gain: 0.92, 0.94 and 0.92 s per token without the gap, 0.93, 0.93 and 0.94 s with it. p99 goes from 1.05 to 1.19 s. The run reads 330 GB either way.

## Tokens

The tokens are identical in all runs of a setting, with and without the gap (`tokens_sha256` in `runs.json`).

## Files

- `runs.json`: order, start time, gap and period of the 53 runs.
- `runs/`: the engine's result and step lines of every run.
- `traces/`: `scripts/soc_trace.py` at 4 samples a second beside every run except the 4-step ones.
- `summary.py`: the tables.

## Commands

```sh
export PIPE_TEMP=0 PIPE_GPU_IDLE_GAP_MS=200 PIPE_GPU_IDLE_GAP_EVERY_S=10
python scripts/qwen_slab_engine.py single <slab> --rows 256 --prompts 16 --cache-gb 0.6 --steps 128
# on both Macs, with PIPE_GPU_IDLE_GAP_MS=0 on the M1
python scripts/qwen_slab_engine.py pipe <slab> <rank> <M4>,<M1> 0-30,31-47 256 2 64 --prompts 16 --distinct-waves 1 --affinity 0 --cache-gb 0.6
```

# The gather window on the M4 alone, with and without the GPU's clock held

Printed by `tables.py` from the files in this folder (December 27, `d5.sh`; chains `d5` and `d9`). Engine of this PR (`106213a`), Qwen3-30B-A3B, 256 rows, 0.6 GiB slab, 24 steps, M4 alone; second half = steps 13–24. The second process only sleeps 20 µs at a time (`ext_helper2.py sleep`); #39's log shows that such a process keeps the M4's GPU at its top clock.

| beside the engine | `DEEPINFER_QWEN_GATHER_WINDOW` | chain, run | tok/s, second half | step, s | read wait per step, s | GB read per step | GPU MHz | GPU powered | GPU W | P cluster W | helper: wakes per second, share of one core |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nothing | off | `d5`, 0 | 68.1 | 3.76 | 1.41 | 8.00 | 951 | 0.83 | 3.53 | 1.36 |  |
| nothing | on | `d5`, 0 | 64.9 | 3.95 | 1.60 | 7.96 | 467 | 0.79 | 1.27 | 1.18 |  |
| a process that sleeps 20 µs at a time | off | `d5`, 0 | 79.7 | 3.21 | 1.63 | 8.00 | 1404 | 0.71 | 4.92 | 2.08 | 29,701, 7.3 % |
| a process that sleeps 20 µs at a time | on | `d5`, 0 | 80.0 | 3.20 | 1.90 | 7.96 | 1070 | 0.57 | 1.58 | 2.24 | 29,655, 7.5 % |
| a process that sleeps 20 µs at a time | on | `d5`, 1 | 80.4 | 3.19 | 1.88 | 7.96 | 1067 | 0.58 | 1.72 | 2.26 | 29,656, 7.4 % |
| a process that sleeps 20 µs at a time | off | `d5`, 1 | 72.7 | 3.52 | 1.90 | 8.00 | 1389 | 0.68 | 5.26 | 1.85 | 29,799, 6.9 % |
| a process that sleeps 20 µs at a time | off | `d9`, 0 | 74.5 | 3.44 | 1.82 | 8.00 | 1371 | 0.69 | 4.61 | 2.14 | 29,681, 7.3 % |
| a process that sleeps 20 µs at a time | on | `d9`, 0 | 71.9 | 3.56 | 2.18 | 7.96 | 1022 | 0.56 | 2.06 | 2.17 | 29,657, 7.4 % |
| a process that sleeps 20 µs at a time | off | `d9`, 1 | 79.3 | 3.23 | 1.62 | 8.00 | 1382 | 0.72 | 5.21 | 1.93 | 29,725, 7.1 % |

| beside the engine | as is: tok/s (GPU MHz) | with the window: tok/s (GPU MHz) |
|---|---|---|
| nothing | 68.1 (951) | 64.9 (467) |
| a process that sleeps 20 µs at a time | 72.7–79.7 (1371–1404) | 71.9–80.4 (1022–1070) |

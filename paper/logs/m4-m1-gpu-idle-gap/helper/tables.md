# A helper process beside streamed GPU work on a base M4: tables

Printed by `tables.py` from the files in this folder (December 27; `d1.sh`, `d3.sh`–`d6.sh` and `d7.sh` (chains `d8`, `d9a`) and `d10.sh` (`d10`–`d12`) are the chains that produced them).

## The pacing probe (`bench_gpu_idle_gap.py --patterns io8`, 40 s after 15 s idle) beside one other process

| beside the probe | where it ran | its wakes per second | ms per unit, seconds 2–8 | after second 25 | GPU MHz, 2–8 s → after 25 s | top state after, % of on-time | GPU powered, 2–8 s → after | GPU W, 2–8 s → after | P cluster awake after second 25, share of time | E cluster awake | P cluster W | GPU W in the idle before | chain | note |
|---|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|---:|---|---|
| nothing |  |  | 16.9 | 53.8 | 1560 → 499 | 0 | 0.71 → 0.87 | 9.2 → 1.8 | 0.03 | 0.99 | 0.05 | 0.08 | `d3` |  |
| nothing; a model download left running on this Mac (six worker threads) |  |  | 17.0 | 55.1 | 1558 → 486 | 0 | 0.71 → 0.87 | 8.7 → 1.7 | 0.04 | 0.33 | 0.05 | 0.05 | `d6` |  |
| sleeps 20 µs at a time | P cores, 3.3 % of one core | 31,002 | 16.7 | 16.7 | 1558 → 1558 | 98 | 0.72 → 0.72 | 9.1 → 9.4 | 1.00 | 0.99 | 0.82 | 0.06 | `d3` |  |
| sleeps 50 µs at a time | P cores, 3.3 % of one core | 12,718 | 16.6 | 17.4 | 1560 → 1507 | 93 | 0.73 → 0.73 | 9.0 → 8.7 | 0.65 | 0.99 | 0.75 | 0.06 | `d4` |  |
| sleeps 100 µs at a time | P cores, 1.6 % of one core | 6,512 | 16.6 | 16.7 | 1560 → 1561 | 99 | 0.72 → 0.72 | 8.8 → 9.4 | 0.40 | 0.99 | 0.57 | 0.23 | `d4` |  |
| sleeps 200 µs at a time | E cores for 72 % of its CPU time, 1.2 % of one core | 3,270 | 16.9 | 25.7 | 1561 → 1026 | 1 | 0.72 → 0.77 | 9.6 → 4.3 | 0.21 | 0.99 | 0.24 | 0.08 | `d4` |  |
| sleeps 200 µs at a time | E cores for 81 % of its CPU time, 1.9 % of one core | 3,233 | 16.9 | 26.0 | 1560 → 1012 | 0 | 0.72 → 0.78 | 8.9 → 4.1 | 0.18 | 0.19 | 0.13 | 0.05 | `d5` |  |
| sleeps 300 µs at a time | E cores for 77 % of its CPU time, 1.5 % of one core | 2,175 | 16.9 | 36.5 | 1556 → 732 | 0 | 0.74 → 0.83 | 8.7 → 2.6 | 0.13 | 0.22 | 0.07 | 0.04 | `d5` |  |
| sleeps 400 µs at a time | E cores, 0.9 % of one core | 1,656 | 17.4 | 17.5 | 1566 → 1570 | 99 | 0.81 → 0.89 | 11.5 → 13.9 | 0.03 | 0.99 | 0.09 | 5.38 | `d4` | other GPU work was running: the GPU drew 5.4 W in the idle before the pattern; not used |
| sleeps 400 µs at a time | E cores for 71 % of its CPU time, 1.3 % of one core | 1,640 | 16.9 | 40.5 | 1557 → 660 | 0 | 0.73 → 0.84 | 9.0 → 2.3 | 0.10 | 0.25 | 0.05 | 0.04 | `d5` |  |
| sleeps 1 ms at a time | E cores for 73 % of its CPU time, 0.5 % of one core | 673 | 16.9 | 47.6 | 1556 → 559 | 0 | 0.72 → 0.87 | 9.1 → 2.0 | 0.05 | 0.99 | 0.04 | 0.66 | `d4` |  |
| sleeps 4 ms at a time | E cores, 0.3 % of one core | 180 | 17.0 | 69.3 | 1556 → 383 | 0 | 0.72 → 0.90 | 8.6 → 1.4 | 0.04 | 0.99 | 0.10 | 0.06 | `d4` |  |
| never sleeps | P cores, 100.0 % of one core | – | 16.7 | 72.1 | 1555 → 363 | 0 | 0.71 → 0.90 | 8.8 → 1.4 | 1.00 | 0.99 | 7.04 | 0.07 | `d3` |  |
| sleeps 20 µs at a time, `taskpolicy -b` | E cores, 0.5 % of one core | 825 | 16.9 | 69.0 | 1556 → 384 | 0 | 0.73 → 0.91 | 8.9 → 1.4 | 0.02 | 0.99 | 0.03 | 0.08 | `d3` |  |
| never sleeps, `taskpolicy -b` | E cores, 95.3 % of one core | – | 17.0 | 69.2 | 1558 → 384 | 0 | 0.70 → 0.90 | 8.7 → 1.4 | 0.01 | 1.00 | 0.01 | 0.07 | `d3` |  |

## DeepSeek-V4.1-Flash, layers 0–9, real weights: batch-1 decode of a fixed 64-token text, three passes in a row

8 GiB expert cache, engine at `cfabcb3` unmodified, `ds_layers.py`. `wall` includes the 200 ms sleeps of the gap arm.

| beside the engine | chain | pass | starts, s after the first | ms per token | wall | compute thread GHz (P cores) | its CPU ms per token | waits for Metal per token | median wait, ms | GPU MHz | top state, % of on-time | GPU W | P cluster W | experts picked (sha) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| nothing | `d1` | 0 | 0.0 | 107.3 | 107.4 | 3.83 | 17.0 | 19 | 2.13 | 955 | 6 | 1.53 | 2.19 | b791e3012fc5 |
| nothing | `d1` | 1 | 9.0 | 104.7 | 104.7 | 3.82 | 16.6 | 19 | 2.16 | 970 | 4 | 1.51 | 2.18 | b791e3012fc5 |
| nothing | `d1` | 2 | 17.9 | 141.6 | 141.6 | 3.77 | 17.3 | 19 | 3.01 | 416 | 0 | 0.88 | 1.68 | b791e3012fc5 |
| sleeps 20 µs at a time | `d1` | 0 | 0.0 | 102.5 | 102.5 | 3.80 | 17.3 | 19 | 2.03 | 1419 | 73 | 2.36 | 2.95 | b791e3012fc5 |
| sleeps 20 µs at a time | `d1` | 1 | 8.8 | 102.7 | 102.7 | 3.79 | 17.0 | 19 | 2.02 | 1432 | 72 | 2.50 | 2.94 | b791e3012fc5 |
| sleeps 20 µs at a time | `d1` | 2 | 17.6 | 107.4 | 107.4 | 3.79 | 17.0 | 19 | 2.03 | 1297 | 76 | 2.33 | 2.89 | b791e3012fc5 |
| nothing; speculative reads off (`SPEC_K = 0`) | `d1` | 0 | 0.0 | 122.7 | 122.7 | 3.85 | 16.8 | 10 | 3.61 | 768 | 4 | 1.12 | 1.89 | b791e3012fc5 |
| nothing; speculative reads off (`SPEC_K = 0`) | `d1` | 1 | 10.1 | 120.7 | 120.7 | 3.83 | 16.2 | 10 | 3.65 | 766 | 3 | 1.10 | 1.87 | b791e3012fc5 |
| nothing; speculative reads off (`SPEC_K = 0`) | `d1` | 2 | 20.2 | 153.8 | 153.8 | 3.79 | 17.1 | 10 | 6.66 | 384 | 0 | 0.80 | 1.44 | b791e3012fc5 |
| nothing; one 200 ms sleep per 3 s between tokens | `d1` | 0 | 0.0 | 108.2 | 114.8 | 3.82 | 17.4 | 19 | 2.15 | 925 | 6 | 1.33 | 2.07 | b791e3012fc5 |
| nothing; one 200 ms sleep per 3 s between tokens | `d1` | 1 | 9.5 | 106.2 | 112.6 | 3.77 | 17.0 | 19 | 2.16 | 935 | 5 | 1.36 | 2.02 | b791e3012fc5 |
| nothing; one 200 ms sleep per 3 s between tokens | `d1` | 2 | 18.9 | 106.2 | 112.8 | 3.79 | 16.9 | 19 | 2.13 | 955 | 4 | 1.47 | 2.04 | b791e3012fc5 |
| nothing; one 200 ms sleep per 3 s between tokens | `d1` | 0 | 0.0 | 109.2 | 115.7 | 3.80 | 17.5 | 19 | 2.12 | 962 | 14 | 1.54 | 2.04 | b791e3012fc5 |
| nothing; one 200 ms sleep per 3 s between tokens | `d1` | 1 | 9.6 | 108.4 | 114.9 | 3.79 | 17.1 | 19 | 2.14 | 972 | 3 | 1.43 | 2.00 | b791e3012fc5 |
| nothing; one 200 ms sleep per 3 s between tokens | `d1` | 2 | 19.3 | 108.7 | 115.2 | 3.80 | 17.1 | 19 | 2.17 | 944 | 5 | 1.44 | 2.01 | b791e3012fc5 |
| nothing; speculative reads off (`SPEC_K = 0`) | `d1` | 0 | 0.0 | 119.7 | 119.7 | 3.88 | 16.8 | 10 | 3.48 | 800 | 3 | 1.21 | 1.99 | b791e3012fc5 |
| nothing; speculative reads off (`SPEC_K = 0`) | `d1` | 1 | 9.8 | 116.3 | 116.3 | 3.86 | 16.3 | 10 | 3.44 | 819 | 6 | 1.33 | 1.95 | b791e3012fc5 |
| nothing; speculative reads off (`SPEC_K = 0`) | `d1` | 2 | 19.7 | 163.8 | 163.8 | 3.80 | 17.4 | 10 | 6.78 | 361 | 0 | 0.75 | 1.79 | b791e3012fc5 |
| sleeps 20 µs at a time | `d1` | 0 | 0.0 | 105.1 | 105.1 | 3.80 | 17.1 | 19 | 2.02 | 1397 | 69 | 2.54 | 2.92 | b791e3012fc5 |
| sleeps 20 µs at a time | `d1` | 1 | 8.9 | 102.4 | 102.4 | 3.79 | 17.0 | 19 | 2.00 | 1478 | 73 | 2.75 | 2.93 | b791e3012fc5 |
| sleeps 20 µs at a time | `d1` | 2 | 17.7 | 107.5 | 107.5 | 3.79 | 16.9 | 19 | 2.00 | 1315 | 79 | 2.49 | 2.86 | b791e3012fc5 |
| nothing | `d1` | 0 | 0.0 | 110.1 | 110.1 | 3.84 | 17.0 | 19 | 2.16 | 914 | 3 | 1.42 | 2.13 | b791e3012fc5 |
| nothing | `d1` | 1 | 9.3 | 108.5 | 108.6 | 3.85 | 16.9 | 19 | 2.17 | 908 | 5 | 1.48 | 2.40 | b791e3012fc5 |
| nothing | `d1` | 2 | 18.6 | 144.1 | 144.1 | 3.80 | 16.9 | 19 | 2.95 | 402 | 0 | 0.86 | 2.66 | b791e3012fc5 |
| sleeps 20 µs at a time, `taskpolicy -b` | `d3` | 0 | 0.0 | 110.2 | 110.2 | 3.81 | 16.6 | 19 | 2.16 | 939 | 8 | 1.61 | 1.66 | b791e3012fc5 |
| sleeps 20 µs at a time, `taskpolicy -b` | `d3` | 1 | 9.3 | 108.3 | 108.3 | 3.79 | 16.1 | 19 | 2.13 | 1014 | 14 | 1.75 | 1.60 | b791e3012fc5 |
| sleeps 20 µs at a time, `taskpolicy -b` | `d3` | 2 | 18.6 | 142.8 | 142.8 | 3.73 | 16.1 | 19 | 2.94 | 446 | 0 | 0.92 | 1.14 | b791e3012fc5 |
| never sleeps | `d3` | 0 | 0.0 | 109.9 | 109.9 | 3.82 | 15.8 | 19 | 2.12 | 961 | 6 | 1.67 | 7.86 | b791e3012fc5 |
| never sleeps | `d3` | 1 | 9.3 | 107.8 | 107.8 | 3.81 | 15.3 | 19 | 2.10 | 984 | 6 | 1.69 | 7.89 | b791e3012fc5 |
| never sleeps | `d3` | 2 | 18.6 | 154.7 | 154.7 | 3.82 | 15.1 | 19 | 4.74 | 338 | 0 | 0.84 | 7.66 | b791e3012fc5 |
| never sleeps, `taskpolicy -b` | `d3` | 0 | 0.0 | 105.8 | 105.8 | 3.78 | 16.0 | 19 | 2.10 | 1083 | 23 | 1.90 | 1.63 | b791e3012fc5 |
| never sleeps, `taskpolicy -b` | `d3` | 1 | 8.9 | 103.2 | 103.2 | 3.79 | 15.8 | 19 | 2.11 | 1088 | 15 | 1.85 | 1.66 | b791e3012fc5 |
| never sleeps, `taskpolicy -b` | `d3` | 2 | 17.8 | 128.5 | 128.5 | 3.74 | 16.0 | 19 | 2.83 | 495 | 0 | 1.03 | 1.33 | b791e3012fc5 |
| sleeps 20 µs at a time | `d3` | 0 | 0.0 | 105.5 | 105.5 | 3.77 | 16.8 | 19 | 2.00 | 1506 | 86 | 2.58 | 2.47 | b791e3012fc5 |
| sleeps 20 µs at a time | `d3` | 1 | 9.0 | 103.2 | 103.2 | 3.77 | 16.2 | 19 | 2.01 | 1515 | 88 | 2.70 | 2.46 | b791e3012fc5 |
| sleeps 20 µs at a time | `d3` | 2 | 17.8 | 105.7 | 105.7 | 3.78 | 16.2 | 19 | 2.00 | 1430 | 88 | 2.69 | 2.45 | b791e3012fc5 |
| nothing | `d3` | 0 | 0.0 | 106.1 | 106.1 | 3.79 | 16.1 | 19 | 2.10 | 1039 | 19 | 1.74 | 1.65 | b791e3012fc5 |
| nothing | `d3` | 1 | 9.0 | 104.6 | 104.6 | 3.78 | 15.8 | 19 | 2.14 | 998 | 9 | 1.61 | 1.64 | b791e3012fc5 |
| nothing | `d3` | 2 | 17.9 | 126.5 | 126.5 | 3.74 | 15.9 | 19 | 2.53 | 521 | 0 | 1.05 | 1.35 | b791e3012fc5 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | `d8` | 0 | 0.0 | 107.8 | 107.8 | 3.79 | 16.5 | 19 | 2.13 | 874 | 3 | 1.35 | 1.89 | b791e3012fc5 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | `d8` | 1 | 9.1 | 105.0 | 105.0 | 3.79 | 16.3 | 19 | 2.10 | 899 | 3 | 1.39 | 1.86 | b791e3012fc5 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | `d8` | 2 | 18.0 | 130.4 | 130.4 | 3.80 | 16.0 | 19 | 2.79 | 457 | 0 | 0.97 | 1.78 | b791e3012fc5 |
| nothing | `d8` | 0 | 0.0 | 108.2 | 108.2 | 3.80 | 16.3 | 19 | 2.14 | 940 | 6 | 1.49 | 1.60 | b791e3012fc5 |
| nothing | `d8` | 1 | 9.1 | 106.5 | 106.5 | 3.80 | 16.6 | 19 | 2.19 | 906 | 7 | 1.47 | 1.67 | b791e3012fc5 |
| nothing | `d8` | 2 | 18.2 | 129.1 | 129.1 | 3.75 | 16.3 | 19 | 2.63 | 513 | 0 | 1.00 | 1.26 | b791e3012fc5 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | `d8` | 0 | 0.0 | 107.4 | 107.4 | 3.79 | 16.3 | 19 | 2.11 | 892 | 5 | 1.41 | 1.85 | b791e3012fc5 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | `d8` | 1 | 9.1 | 104.4 | 104.4 | 3.79 | 16.2 | 19 | 2.09 | 948 | 8 | 1.62 | 1.88 | b791e3012fc5 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | `d8` | 2 | 17.9 | 132.4 | 132.4 | 3.81 | 16.1 | 19 | 2.82 | 443 | 0 | 0.94 | 1.66 | b791e3012fc5 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | `d9a` | 0 | 0.0 | 101.5 | 101.5 | 3.78 | 16.8 | 19 | 1.99 | 1510 | 87 | 2.66 | 2.41 | b791e3012fc5 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | `d9a` | 1 | 8.6 | 99.5 | 99.5 | 3.76 | 16.1 | 19 | 1.98 | 1527 | 91 | 2.89 | 2.41 | b791e3012fc5 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | `d9a` | 2 | 17.2 | 103.5 | 103.5 | 3.78 | 16.6 | 19 | 1.98 | 1510 | 88 | 2.48 | 2.55 | b791e3012fc5 |
| nothing | `d9a` | 0 | 0.0 | 113.5 | 113.5 | 3.82 | 16.7 | 19 | 2.22 | 841 | 0 | 1.27 | 1.80 | b791e3012fc5 |
| nothing | `d9a` | 1 | 9.5 | 106.6 | 106.6 | 3.80 | 16.1 | 19 | 2.16 | 922 | 6 | 1.42 | 1.59 | b791e3012fc5 |
| nothing | `d9a` | 2 | 18.6 | 129.8 | 129.8 | 3.75 | 16.5 | 19 | 2.65 | 506 | 0 | 0.99 | 1.26 | b791e3012fc5 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | `d9a` | 0 | 0.0 | 101.8 | 101.8 | 3.79 | 17.1 | 19 | 1.98 | 1501 | 87 | 2.51 | 2.52 | b791e3012fc5 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | `d9a` | 1 | 8.7 | 99.7 | 99.6 | 3.78 | 16.5 | 19 | 1.99 | 1517 | 88 | 2.63 | 2.52 | b791e3012fc5 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | `d9a` | 2 | 17.2 | 99.8 | 99.8 | 3.77 | 16.2 | 19 | 1.98 | 1477 | 89 | 2.67 | 2.47 | b791e3012fc5 |

| beside the engine | runs | ms per token, first two passes | third pass (from second 18 on) | third pass, wall | GPU MHz, first two → third |
|---|---:|---|---|---|---|
| nothing | 5 | 104.6–113.5 | 126.5–144.1 | 126.5–144.1 | 841–1039 → 402–521 |
| sleeps 20 µs at a time | 3 | 102.4–105.5 | 105.7–107.5 | 105.7–107.5 | 1397–1515 → 1297–1430 |
| nothing; speculative reads off (`SPEC_K = 0`) | 2 | 116.3–122.7 | 153.8–163.8 | 153.8–163.8 | 766–819 → 361–384 |
| nothing; one 200 ms sleep per 3 s between tokens | 2 | 106.2–109.2 | 106.2–108.7 | 112.8–115.2 | 925–972 → 944–955 |
| sleeps 20 µs at a time, `taskpolicy -b` | 1 | 108.3–110.2 | 142.8 | 142.8 | 939–1014 → 446 |
| never sleeps | 1 | 107.8–109.9 | 154.7 | 154.7 | 961–984 → 338 |
| never sleeps, `taskpolicy -b` | 1 | 103.2–105.8 | 128.5 | 128.5 | 1083–1088 → 495 |
| nothing; inside the engine process, the helper thread of PR #33 (`tick`) during each wait for Metal | 2 | 104.4–107.8 | 130.4–132.4 | 130.4–132.4 | 874–948 → 443–457 |
| nothing; inside the engine process, a thread that sleeps 20 µs at a time throughout | 2 | 99.5–101.8 | 99.8–103.5 | 99.8–103.5 | 1501–1527 → 1477–1510 |

## Qwen3-30B-A3B, the long setting of this PR on the M4 alone (256 rows, 0.6 GiB slab, 64 steps)

| arm | beside the engine | chain | tok/s, steps 1–8 | tok/s, steps 9–64 | step, s | read wait, s | GPU MHz | top state, % of on-time | GPU W | P cluster W | steps with reads under 3.6 GB/s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| one 200 ms gap per 3 s | nothing | `d4` | 76.8 | 72.6 | 3.52 | 1.77 | 1471 | 66 | 4.23 | 1.23 | 1 |
| no gap | nothing | `d4` | 81.5 | 64.8 | 3.95 | 1.46 | 908 | 4 | 3.25 | 1.21 | 0 |
| no gap | sleeps 20 µs at a time | `d4` | 79.2 | 74.1 | 3.46 | 1.80 | 1384 | 76 | 5.02 | 1.77 | 3 |
| one 200 ms gap per 3 s | nothing | `d5` | 81.9 | 72.2 | 3.55 | 1.76 | 1452 | 61 | 4.09 | 1.29 | 0 |
| no gap | nothing | `d5` | 74.3 | 65.4 | 3.91 | 1.42 | 916 | 3 | 3.21 | 1.20 | 0 |
| no gap | sleeps 20 µs at a time | `d5` | 86.3 | 71.7 | 3.57 | 1.87 | 1357 | 73 | 4.69 | 2.10 | 7 |

## The probe for 9 and 20 minutes (`d10.sh`, `SECS=1200` and `SECS=540`), the model download left running

Seconds after second 25. "Full" = a 0.25 s sample in which the GPU was powered 97 % of the time or more: the probe alone keeps it powered 71–92 %, so such a sample means other work was on the GPU (the Mac was as its user left it; macOS media analysis was running when checked at 08:18, after `d12`). A fast spell is a run of seconds under 30 ms per unit that starts under 22 ms.

| chain | beside the probe | seconds | mean ms per unit | seconds under 22 ms | seconds at 40 ms or more | GPU MHz | fast spells: number, length in s | spells with a full sample in the 3 s before their start | GPU W in the idle before |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `d10` | nothing | 1145 | 38.7 | 539 | 584 | 953 | 16, 7–58 | 16 of 16 | 0.04 |
| `d11` | nothing | 502 | 40.0 | 212 | 280 | 909 | 6, 24–70 | 6 of 6 | 3.71 |
| `d12` | sleeps 20 µs at a time | 508 | 17.4 | 508 | 0 | 1527 | 0 | 0 of 0 | 0.06 |

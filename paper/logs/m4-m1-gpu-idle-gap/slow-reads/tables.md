# Slow reads on the M4: tables

Printed by `make_tables.py` from the files in this folder.

## The engine: slow steps against usual steps

`s1`: 64 steps, 203,976 `preadv` calls, 541.4 GB; `s2`: 64 steps, 203,976 `preadv` calls, 541.4 GB. Steps with the GPU at 1200 MHz or more: 120.

| steps | n | blocked-read rate, GB/s | engine read, GB | drive read, GB | drive wrote, MB | `preadv` median, ms | p90, ms | reads in flight | time with a read in flight, s of step | drive time per read op, ms | NAND °C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| slow (under 3.6 GB/s) | 4 | 3.04 | 8.06 | 8.00 | 0 | 8.74 | 11.57 | 7.60 | 3.61 of 4.55 | 7.22 | 51 |
| usual (4.2 GB/s or more) | 113 | 4.79 | 8.28 | 8.22 | 0 | 6.42 | 7.08 | 7.69 | 2.56 of 3.49 | 4.67 | 47 |

Slow steps: `s2` step 15, `s2` step 17, `s2` step 18, `s2` step 43.

## The engine: one episode second by second

`s2`, seconds 45 to 85 of the run in bins of 5 s.

| s | `preadv` calls | median, ms | p90, ms | engine read, GB/s | drive time per read op, ms | drive wrote, MB/s | NAND °C | thermal pressure |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 45–50 | 4439 | 6.52 | 8.04 | 2.36 | 5.14 | 0.1 | 49 | 0 |
| 50–55 | 4296 | 6.51 | 8.64 | 2.28 | 5.13 | 0.1 | 49 | 0 |
| 55–60 | 3392 | 8.03 | 11.49 | 1.80 | 6.50 | 0.1 | 49 | 0 |
| 60–65 | 3014 | 9.08 | 11.63 | 1.60 | 7.50 | 0.5 | 50 | 0 |
| 65–70 | 3051 | 9.09 | 11.68 | 1.62 | 7.58 | 0.2 | 51 | 0 |
| 70–75 | 3277 | 9.05 | 11.57 | 1.74 | 7.54 | 0.1 | 51 | 0 |
| 75–80 | 4471 | 6.45 | 7.52 | 2.37 | 5.01 | 0.1 | 51 | 0 |
| 80–85 | 4373 | 6.41 | 7.15 | 2.32 | 4.56 | 0.1 | 49 | 0 |

## The model-free reader: every run, in the order they ran

A second is slow when the median `preadv` in it took more than 8 ms. Passes are the bytes read from the drive divided by the span.

| run | span | span GB | read by the reader, GB | read from the drive, GB | passes over the span before → after | slow seconds of 180 | first slow second (passes by then) | usual seconds: median ms / p90 ms / GB/s | slow seconds: median ms / GB/s | NAND °C |
|---|---|---:|---:|---:|---|---:|---|---|---|---|
| `p1-qwen` | originals | 16.3 | 593.1 | 589.2 | n+0 → n+36 | 8 | 134 (n+27) | 6.30 / 6.79 / 3.37 | 10.08 / 2.17 | 33–39 |
| `p2-ds` | DeepSeek, 15 GiB | 16.1 | 615.6 | 615.5 | 0 → 38 | 0 | - | 6.22 / 6.77 / 3.42 | - / - | 35–39 |
| `p3-orig` | originals | 16.3 | 1313.3 | 551.0 | n+36 → n+70 | not counted: 58% of the bytes came from the page cache | | | | 32–39 |
| `p4-copy` | copy | 16.3 | 622.1 | 622.1 | 0 → 38 | 1 | 129 (27) | 6.14 / 6.54 / 3.47 | 10.44 / 2.34 | 38–39 |
| `p5-orig` | originals | 16.3 | 1309.2 | 552.6 | n+70 → n+104 | not counted: 58% of the bytes came from the page cache | | | | 36–40 |
| `p6-copy` | copy | 16.3 | 612.3 | 612.2 | 38 → 76 | 0 | - | 6.25 / 6.69 / 3.41 | - / - | 38–47 |
| `p7-orig` | originals | 16.3 | 540.6 | 540.5 | n+104 → n+137 | 49 | 42 (n+112) | 6.29 / 6.72 / 3.38 | 10.30 / 2.11 | 33–38 |
| `p8-copy` | copy | 16.3 | 595.7 | 595.6 | 76 → 112 | 13 | 97 (95) | 6.24 / 6.69 / 3.40 | 8.66 / 2.29 | 36–46 |
| `p9-orig` | originals | 16.3 | 560.6 | 560.7 | n+137 → n+171 | 35 | 28 (n+142) | 6.23 / 6.83 / 3.38 | 10.31 / 2.11 | 37–48 |
| `p10-copy` | copy | 16.3 | 581.8 | 581.6 | 112 → 148 | 13 | 79 (128) | 6.39 / 6.78 / 3.33 | 8.91 / 2.22 | 38–39 |
| `p11-ds` | DeepSeek, 15 GiB | 16.1 | 612.1 | 612.0 | 38 → 76 | 1 | 179 (76) | 6.21 / 6.77 / 3.43 | 10.06 / 2.16 | 34–47 |
| `p12-copy` | copy | 16.3 | 521.7 | 521.5 | 148 → 180 | 68 | 23 (152) | 6.20 / 6.68 / 3.43 | 8.63 / 2.29 | 39–39 |
| `p13-ds` | DeepSeek, 15 GiB | 16.1 | 564.3 | 564.2 | 76 → 111 | 38 | 23 (81) | 6.18 / 6.63 / 3.44 | 8.64 / 2.32 | 37–40 |
| `p14-copy` | copy | 16.3 | 580.5 | 580.4 | 180 → 215 | 28 | 18 (183) | 6.18 / 6.68 / 3.43 | 8.67 / 2.29 | 38–48 |
| `p15-copy` | copy | 16.3 | 542.4 | 542.3 | 215 → 249 | 52 | 60 (226) | 6.24 / 6.70 / 3.41 | 8.70 / 2.28 | 32–38 |
| `p16-wide` | DeepSeek, 36 GB | 36.0 | 614.4 | 614.3 | 0 → 17 | 0 | - | 6.22 / 6.74 / 3.42 | - / - | 36–40 |
| `p17-orig` | originals | 16.3 | 573.2 | 569.5 | n+171 → n+206 | 35 | 34 (n+178) | 6.12 / 6.59 / 3.48 | 10.15 / 2.16 | 37–48 |
| `p18-wide` | DeepSeek, 36 GB | 36.0 | 605.2 | 605.1 | 17 → 34 | 0 | - | 6.28 / 6.94 / 3.38 | - / - | 48–48 |
| `p19-wide` | DeepSeek, 36 GB | 36.0 | 612.2 | 612.1 | 34 → 51 | 0 | - | 6.24 / 6.77 / 3.41 | - / - | 30–45 |
| `p20-wide` | DeepSeek, 36 GB | 36.0 | 517.0 | 517.0 | 51 → 65 | 78 | 51 (55) | 6.29 / 6.96 / 3.33 | 8.75 / 2.29 | 36–43 |
| `p21-wide` | DeepSeek, 36 GB | 36.0 | 575.4 | 575.4 | 65 → 81 | 27 | 43 (69) | 6.29 / 6.82 / 3.38 | 8.76 / 2.29 | 37–41 |
| `p22-wide` | DeepSeek, 36 GB | 36.0 | 606.9 | 607.1 | 81 → 98 | 0 | - | 6.30 / 6.81 / 3.38 | - / - | 37–38 |

## The model-free reader: slow seconds by span

| span | what it is | slow seconds of 180 in each run, in order (passes over the span before → after) |
|---|---|---|
| originals | the 48 Qwen expert files the engine reads, written Dec 24 and read by every engine run of this folder and of #41 since | 8 (n+0 → n+36); 49 (n+104 → n+137); 35 (n+137 → n+171); 35 (n+171 → n+206) |
| DeepSeek, 15 GiB | the first 5 GiB of three DeepSeek-V4.1-Flash expert files (L00–L02), written Dec 27 by the converter, read by nothing but these runs | 0 (0 → 38); 1 (38 → 76); 38 (76 → 111) |
| copy | a byte copy of those 48 files, written Dec 27 04:12, read by nothing but these runs | 1 (0 → 38); 0 (38 → 76); 13 (76 → 112); 13 (112 → 148); 68 (148 → 180); 28 (180 → 215); 52 (215 → 249) |
| DeepSeek, 36 GB | seven other DeepSeek expert files (L03–L09), whole, written Dec 27 by the converter, read by nothing but these runs | 0 (0 → 17); 0 (17 → 34); 0 (34 → 51); 78 (51 → 65); 27 (65 → 81); 0 (81 → 98) |

## The model-free reader: clusters

| run | span | clusters of slow seconds (slow seconds at most 2 s apart) |
|---|---|---|
| `p1-qwen` | originals | 8 s from second 134 |
| `p4-copy` | copy | 1 s from second 129 |
| `p7-orig` | originals | 11 s from second 42, 38 s from second 64 |
| `p8-copy` | copy | 13 s from second 97 |
| `p9-orig` | originals | 25 s from second 28, 10 s from second 170 |
| `p10-copy` | copy | 13 s from second 79 |
| `p11-ds` | DeepSeek, 15 GiB | 1 s from second 179 |
| `p12-copy` | copy | 13 s from second 23, 15 s from second 38, 2 s from second 56, 11 s from second 60, 1 s from second 74, 22 s from second 111, 7 s from second 137 |
| `p13-ds` | DeepSeek, 15 GiB | 12 s from second 23, 11 s from second 37, 3 s from second 51, 13 s from second 151 |
| `p14-copy` | copy | 13 s from second 18, 12 s from second 132, 3 s from second 177 |
| `p15-copy` | copy | 13 s from second 60, 13 s from second 81, 22 s from second 121, 2 s from second 145, 3 s from second 153 |
| `p17-orig` | originals | 12 s from second 34, 11 s from second 139, 12 s from second 159 |
| `p20-wide` | DeepSeek, 36 GB | 56 s from second 51, 3 s from second 109, 21 s from second 159 |
| `p21-wide` | DeepSeek, 36 GB | 13 s from second 43, 14 s from second 64 |

Cluster lengths over all runs, s: 1, 1, 1, 2, 2, 3, 3, 3, 3, 7, 8, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 15, 21, 22, 22, 25, 38, 56.

## The model-free reader: what else the drive did

| run | span | seconds: usual / slow | drive wrote, MB/s: usual / slow | drive read beyond the reader, MB/s: usual / slow | drive time per read op, ms: usual / slow | processes other than the reader that moved 1 MB or more in a slow second, MB over the run | processes not readable without root |
|---|---|---|---|---|---|---|---|
| `p1-qwen` | originals | 172 / 8 | 0.35 / 3.38 | -21.66 / -14.01 | 2.64 / 7.35 | none | 252 of 618 |
| `p2-ds` | DeepSeek, 15 GiB | 180 / 0 | 0.19 / - | -0.48 / - | 4.34 / - | none | 253 of 622 |
| `p4-copy` | copy | 179 / 1 | 0.25 / 0.06 | -0.38 / 7.17 | 5.43 / 8.71 | none | 250 of 619 |
| `p6-copy` | copy | 180 / 0 | 0.16 / - | -0.30 / - | 5.15 / - | none | 250 of 618 |
| `p7-orig` | originals | 131 / 49 | 0.23 / 0.12 | -1.06 / 0.76 | 3.68 / 7.50 | none | 250 of 618 |
| `p8-copy` | copy | 167 / 13 | 2.44 / 0.11 | -0.52 / 0.39 | 5.27 / 9.25 | none | 257 of 630 |
| `p9-orig` | originals | 145 / 35 | 2.08 / 1.54 | 0.32 / -0.48 | 3.96 / 7.47 | none | 258 of 631 |
| `p10-copy` | copy | 167 / 13 | 2.29 / 4.16 | -0.72 / 0.24 | 5.27 / 9.49 | none | 253 of 625 |
| `p11-ds` | DeepSeek, 15 GiB | 179 / 1 | 1.30 / 3.32 | -0.30 / 8.80 | 4.35 / 10.22 | other 2.3 | 271 of 641 |
| `p12-copy` | copy | 112 / 68 | 1.18 / 1.95 | -1.43 / 0.02 | 5.30 / 8.98 | other 19.7 | 250 of 621 |
| `p13-ds` | DeepSeek, 15 GiB | 142 / 38 | 1.17 / 1.15 | -0.63 / 0.83 | 4.95 / 8.76 | none | 260 of 630 |
| `p14-copy` | copy | 152 / 28 | 1.23 / 0.75 | -0.55 / 0.12 | 5.12 / 8.96 | none | 250 of 621 |
| `p15-copy` | copy | 128 / 52 | 0.98 / 1.23 | -0.99 / 0.18 | 5.00 / 8.98 | none | 251 of 624 |
| `p16-wide` | DeepSeek, 36 GB | 180 / 0 | 1.14 / - | -0.83 / - | 4.77 / - | none | 250 of 619 |
| `p17-orig` | originals | 145 / 35 | 1.01 / 1.14 | -22.16 / -13.55 | 3.66 / 7.38 | none | 268 of 640 |
| `p18-wide` | DeepSeek, 36 GB | 180 / 0 | 1.34 / - | -0.37 / - | 5.16 / - | none | 250 of 621 |
| `p19-wide` | DeepSeek, 36 GB | 180 / 0 | 1.25 / - | -0.55 / - | 4.78 / - | none | 250 of 623 |
| `p20-wide` | DeepSeek, 36 GB | 102 / 78 | 1.28 / 0.92 | -0.39 / 0.18 | 4.51 / 8.96 | other 5.7 | 250 of 620 |
| `p21-wide` | DeepSeek, 36 GB | 153 / 27 | 0.95 / 1.15 | -0.16 / -0.19 | 4.63 / 8.94 | other 1.4 | 251 of 625 |
| `p22-wide` | DeepSeek, 36 GB | 180 / 0 | 0.33 / - | 1.33 / - | 4.56 / - | none | 278 of 649 |

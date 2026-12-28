### 1. Speed (second half of the 24 steps, 256 rows)

| run | option | cache GiB | tok/s | s per step | SSD GB read per step |
|---|---|---:|---:|---:|---:|
| P01 | unset | 0.6 | 69.4 | 3.69 | 8.04 |
| P02 | on | 0.6 | 62.6 | 4.09 | 7.98 |
| P03 | on | 4 | 110.4 | 2.32 | 4.59 |
| P04 | unset | 4 | 121.6 | 2.11 | 4.80 |
| P05 | on | 0.6 | 65.2 | 3.93 | 7.98 |
| P06 | unset | 0.6 | 66.8 | 3.83 | 8.04 |
| P07 | unset | 4 | 121.7 | 2.10 | 4.80 |
| P08 | on | 4 | 108.0 | 2.37 | 4.59 |
| S01 | on, each gather evaluated alone | 0.6 | 62.5 | 4.09 | 7.98 |
| S02 | on, each gather evaluated alone | 4 | 114.0 | 2.25 | 4.59 |
| T01 | on, each gather evaluated alone | 0.6 | 65.3 | 3.92 | 7.98 |
| T02 | on, each gather evaluated alone | 4 | 114.2 | 2.24 | 4.59 |

### 2. What the option launches in a decode step (mean of steps 12-23; a step is 48 layers x 2,048 pairs = 98,304 pairs)

| run | cache GiB | launches: as is / view / gathered | pairs in gathered launches | distinct slots gathered | weight GB gathered | s waiting in `mx.eval` of the gathers | pairs added by repeating | s per step: unset | on | this run |
|---|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| S01 | 0.6 | 0.0 / 6.8 / 214.2 | 98.1% | 3,121 | 8.28 | 0.412 | 0 | 3.69 / 3.83 | 4.09 / 3.93 | 4.09 |
| S02 | 4 | 0.0 / 3.3 / 217.6 | 99.9% | 3,162 | 8.39 | 0.421 | 0 | 2.11 / 2.10 | 2.32 / 2.37 | 2.25 |

The `mx.eval` wait also covers whatever the GPU had queued before the gathers, so it is not the time of the copy alone and does not give the speed of either kernel (see `bench/` for the kernel alone).

### 3. Whole run (the prefill of the 16 prompts and the 24 steps)

| run | cache GiB | pairs | launches: as is / view / gathered | weight GB gathered | s waiting in `mx.eval` of the gathers | launches with repeated pairs | pairs added by repeating |
|---|---:|---:|---|---:|---:|---:|---:|
| P02 | 0.6 | 2,555,904 | 21 / 340 / 5,193 | 200.6 | – | 2 | 27 |
| P03 | 4 | 2,555,904 | 0 / 268 / 5,286 | 204.2 | – | 2 | 27 |
| P05 | 0.6 | 2,555,904 | 21 / 340 / 5,193 | 200.6 | – | 2 | 27 |
| P08 | 4 | 2,555,904 | 0 / 268 / 5,286 | 204.2 | – | 2 | 27 |
| S01 | 0.6 | 2,555,904 | 21 / 340 / 5,193 | 200.6 | 9.79 | 2 | 27 |
| S02 | 4 | 2,555,904 | 0 / 268 / 5,286 | 204.2 | 9.36 | 2 | 27 |
| T01 | 0.6 | 2,555,904 | 21 / 340 / 5,193 | 200.6 | 10.08 | 2 | 27 |
| T02 | 4 | 2,555,904 | 0 / 268 / 5,286 | 204.2 | 9.55 | 2 | 27 |

The repeated pairs are all before the end of step 0 (the prefill and the first step): [27, 27] in the runs with per-step counts.

### 4. Generated tokens (greedy; 16 prompts × 16 copies, 24 steps)

| option | cache GiB | runs | distinct outputs | the 16 copies of every prompt identical |
|---|---:|---:|---:|---|
| on | 0.6 | 4 (P02, P05, S01, T01) | 1 | yes |
| on | 4 | 4 (P03, P08, S02, T02) | 1 | yes |
| unset | 0.6 | 2 (P01, P06) | 1 | yes |
| unset | 4 | 2 (P04, P07) | 1 | yes |

| compared | tokens equal % | prompts with every token equal, of 16 | first step that differs |
|---|---:|---:|---:|
| cache 0.6 GiB: unset vs on (same budget) | 59.11 | 7 | 0 |
| cache 4 GiB: unset vs on (same budget) | 63.02 | 6 | 1 |
| unset: cache 0.6 vs 4 GiB | 77.60 | 9 | 0 |
| on: cache 0.6 vs 4 GiB | 100.00 | 16 | – |

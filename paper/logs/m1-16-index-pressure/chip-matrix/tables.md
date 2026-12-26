# Every opt-in of the index path on the base M1 (`chip-matrix/`)

- run 1: Apple M1, 16 GiB, MLX 0.33.0, indexer SHA-1 `f9870c2044d0`, ops SHA-1 `0cbcb7f42216`, 6 trials per arm, swap in use at start 272 MB
- run 2 (arms mirrored): Apple M1, 16 GiB, MLX 0.33.0, indexer SHA-1 `f9870c2044d0`, ops SHA-1 `0cbcb7f42216`, 6 trials per arm, swap in use at start 272 MB

Every cell is the median of 6 trials in ms, run 1 / run 2. Each arm is interleaved with the baseline named in its table, in one process.

## Dense Top-512 (`experiments/dosa_captured_ab.py`'s `measure()`), 256 queries

### `selection`: baseline `tiled`

- `scan4`: `DEEPINFER_RADIX_SCAN4=1` (Issue #12 #7)
- `bands`: `DEEPINFER_RADIX_BANDS=1` (PR #22, base M6)

| capture | arm | baseline, ms | arm, ms | change | Top-512 equal to baseline and to capture | MLX peak above start, GiB: baseline → arm |
|---|---|---:|---:|---:|---|---|
| 32K | `scan4` | 27.7 / 27.9 | 27.7 / 27.6 | -0% / -1% | yes | 0.26 → 0.26 |
| 32K | `bands` | 27.7 / 27.9 | 29.1 / 27.5 | +5% / -1% | yes | 0.26 → 0.26 |
| 262K | `scan4` | 245 / 231 | 233 / 235 | -5% / +2% | yes | 2.16 → 2.16 |
| 262K | `bands` | 245 / 231 | 246 / 232 | +0% / +0% | yes | 2.16 → 2.16 |
| 393K | `scan4` | 363 / 349 | 359 / 365 | -1% / +5% | yes | 3.14 → 3.14 |
| 393K | `bands` | 363 / 349 | 360 / 348 | -1% / -0% | yes | 3.14 → 3.14 |
| 524K | `scan4` | 484 / 468 | 487 / 465 | +1% / -1% | yes | 4.02 → 4.02 |
| 524K | `bands` | 484 / 468 | 478 / 466 | -1% / -0% | yes | 4.02 → 4.02 |
| 393K, 16 queries | `scan4` | 23.4 / 23.4 | 22.8 / 22.9 | -2% / -2% | yes | 0.19 → 0.19 |
| 393K, 16 queries | `bands` | 23.4 / 23.4 | 22.4 / 22.7 | -4% / -3% | yes | 0.19 → 0.19 |

### `queue`: baseline `auto`

- `queue`: `DEEPINFER_INDEXER_QUEUE=1` (PR #15, base M4)

| capture | arm | baseline, ms | arm, ms | change | Top-512 equal to baseline and to capture | MLX peak above start, GiB: baseline → arm |
|---|---|---:|---:|---:|---|---|
| 32K | `queue` | 28.0 / 27.7 | not taken at this size | | | |
| 262K | `queue` | 243 / 234 | 239 / 235 | -2% / +0% | yes | 2.04 → 0.56 |
| 393K | `queue` | 366 / 352 | 361 / 359 | -1% / +2% | yes | 3.14 → 1.02 |
| 524K | `queue` | 479 / 467 | 482 / 476 | +1% / +2% | yes | 4.15 → 1.35 |
| 393K, 16 queries | `queue` | 22.5 / 22.2 | not taken at this size | | | |

### `prescreen`: baseline `tiled`

- `prescreen_gather`: `DEEPINFER_BLOCK_PRESCREEN=1` (PR #20, base M5)
- `prescreen_recompute`: `DEEPINFER_BLOCK_PRESCREEN=recompute` (PR #20, base M5)

| capture | arm | baseline, ms | arm, ms | change | Top-512 equal to baseline and to capture | MLX peak above start, GiB: baseline → arm |
|---|---|---:|---:|---:|---|---|
| 32K | `prescreen_gather` | 28.0 / 27.7 | not taken at this size | | | |
| 32K | `prescreen_recompute` | 28.0 / 27.7 | not taken at this size | | | |
| 262K | `prescreen_gather` | 236 / 242 | 241 / 232 | +2% / -4% | yes | 2.15 → 2.16 |
| 262K | `prescreen_recompute` | 236 / 242 | 328 / 328 | +39% / +35% | yes | 2.15 → 0.04 |
| 393K | `prescreen_gather` | 363 / 351 | 356 / 359 | -2% / +2% | yes | 3.14 → 3.14 |
| 393K | `prescreen_recompute` | 363 / 351 | 470 / 469 | +29% / +34% | yes | 3.14 → 0.06 |
| 524K | `prescreen_gather` | 470 / 466 | 472 / 461 | +0% / -1% | yes | 4.14 → 4.14 |
| 524K | `prescreen_recompute` | 470 / 466 | 608 / 608 | +29% / +30% | yes | 4.14 → 0.08 |
| 393K, 16 queries | `prescreen_gather` | 22.9 / 23.3 | 22.4 / 22.3 | -2% / -4% | yes | 0.25 → 0.25 |
| 393K, 16 queries | `prescreen_recompute` | 22.9 / 23.3 | 44.3 / 44.3 | +94% / +90% | yes | 0.25 → 0.05 |

### `m1_family`: baseline `tiled`

- `m1_max_sum4`: 4-key head reduction, device answered `Apple M1 Max` (PR #21, M1 Max)
- `m1_pro_pairs`: `DEEPINFER_M1_PRO_PAIRS=1`, device answered `Apple M1 Pro` (PR #24, M1 Pro)

| capture | arm | baseline, ms | arm, ms | change | Top-512 equal to baseline and to capture | MLX peak above start, GiB: baseline → arm |
|---|---|---:|---:|---:|---|---|
| 32K | `m1_max_sum4` | 29.9 / 27.5 | 28.0 / 27.3 | -6% / -1% | yes | 0.26 → 0.26 |
| 32K | `m1_pro_pairs` | 29.9 / 27.5 | not taken at this size | | | |
| 262K | `m1_max_sum4` | 236 / 233 | 239 / 232 | +1% / -0% | yes | 2.16 → 2.16 |
| 262K | `m1_pro_pairs` | 236 / 233 | 241 / 240 | +2% / +3% | yes | 2.16 → 0.60 |
| 393K | `m1_max_sum4` | 365 / 353 | 358 / 347 | -2% / -2% | yes | 3.14 → 3.14 |
| 393K | `m1_pro_pairs` | 365 / 353 | 362 / 356 | -1% / +1% | yes | 3.14 → 0.64 |
| 524K | `m1_max_sum4` | 496 / 469 | 486 / 469 | -2% / +0% | yes | 4.15 → 4.15 |
| 524K | `m1_pro_pairs` | 496 / 469 | 477 / 472 | -4% / +1% | yes | 4.15 → 0.69 |
| 393K, 16 queries | `m1_max_sum4` | 23.7 / 22.8 | not taken at this size | | | |
| 393K, 16 queries | `m1_pro_pairs` | 23.7 / 22.8 | not taken at this size | | | |

### `other_chips`: baseline `tiled`

- `m5_dense`: `DEEPINFER_M5_DENSE=1`, device answered `Apple M5 Pro` (PR #16, M5 Pro)
- `m6_mpp`: `DEEPINFER_M6_MPP=1`, device answered `Apple M6` (PR #25, base M6)
- `m4_max_dense`: `DEEPINFER_M4_MAX_DENSE=1`, device answered `Apple M4 Max` (PR #26, M4 Max)
- `m5_exact_tiles`: `DEEPINFER_M5_EXACT_TILES=1`, device answered `Apple M5` (PR #20, base M5)

| capture | arm | baseline, ms | arm, ms | change | Top-512 equal to baseline and to capture | MLX peak above start, GiB: baseline → arm |
|---|---|---:|---:|---:|---|---|
| 32K | `m5_dense` | 30.6 / 27.7 | does not build here | | | |
| 32K | `m6_mpp` | 30.6 / 27.7 | does not build here | | | |
| 32K | `m4_max_dense` | 30.6 / 27.7 | not taken at this size | | | |
| 32K | `m5_exact_tiles` | 30.6 / 27.7 | not taken at this size | | | |
| 262K | `m5_dense` | 239 / 236 | does not build here | | | |
| 262K | `m6_mpp` | 239 / 236 | does not build here | | | |
| 262K | `m4_max_dense` | 239 / 236 | 212 / 210 | -11% / -11% | yes | 2.16 → 0.10 |
| 262K | `m5_exact_tiles` | 239 / 236 | does not build here | | | |
| 393K | `m5_dense` | 362 / 352 | does not build here | | | |
| 393K | `m6_mpp` | 362 / 352 | does not build here | | | |
| 393K | `m4_max_dense` | 362 / 352 | 314 / 313 | -13% / -11% | yes | 3.14 → 0.14 |
| 393K | `m5_exact_tiles` | 362 / 352 | does not build here | | | |
| 524K | `m5_dense` | 487 / 476 | does not build here | | | |
| 524K | `m6_mpp` | 487 / 476 | does not build here | | | |
| 524K | `m4_max_dense` | 487 / 476 | 428 / 415 | -12% / -13% | yes | 4.15 → 0.19 |
| 524K | `m5_exact_tiles` | 487 / 476 | does not build here | | | |
| 393K, 16 queries | `m5_dense` | 23.6 / 22.9 | does not build here | | | |
| 393K, 16 queries | `m6_mpp` | 23.6 / 22.9 | does not build here | | | |
| 393K, 16 queries | `m4_max_dense` | 23.6 / 22.9 | not taken at this size | | | |
| 393K, 16 queries | `m5_exact_tiles` | 23.6 / 22.9 | not taken at this size | | | |

Arms that do not build on this Mac:

- `m5_dense`: RuntimeError: [metal::Device] Unable to build metal library from source | mlx/backend/metal/kernels/utils.h:540:18: fatal error: 'MetalPerformancePrimitives/MetalPerformancePrimitives.h' file not found
- `m6_mpp`: RuntimeError: [metal::Device] Unable to build metal library from source | mlx/backend/metal/kernels/utils.h:540:18: fatal error: 'MetalPerformancePrimitives/MetalPerformancePrimitives.h' file not found
- `m5_exact_tiles`: RuntimeError: [metal::Device] Unable to build metal library from source | mlx/backend/metal/kernels/utils.h:601:10: fatal error: 'MetalPerformancePrimitives/MetalPerformancePrimitives.h' file not found

## `radix_topk_sorted` alone on the finished score matrix, Top-512

| capture | default, ms | `DEEPINFER_RADIX_SCAN4=1`, ms | change | `DEEPINFER_RADIX_BANDS=1`, ms | change | ids equal |
|---|---:|---:|---:|---:|---:|---|
| 32K | 0.91 / 0.91 | 0.77 / 0.80 | -15% / -13% | 0.78 / 0.79 | -14% / -14% | yes |
| 262K | 7.01 / 6.20 | 5.48 / 5.12 | -22% / -18% | 4.46 / 3.93 | -36% / -37% | yes |
| 393K | 9.22 / 9.16 | 7.42 / 7.48 | -20% / -18% | 5.71 / 5.39 | -38% / -41% | yes |
| 524K | 12.4 / 12.5 | 10.3 / 9.85 | -17% / -21% | 7.10 / 7.07 | -43% / -44% | yes |
| 393K, 16 queries | 1.42 / 1.39 | 1.14 / 1.10 | -20% / -21% | 0.79 / 0.79 | -45% / -43% | yes |

## The candidate-source call (token Top-512 and 2,048 candidate blocks), 256 queries

| capture | `tiled`, ms | `block`, ms | change | `DEEPINFER_L20_BLOCK_FIRST=1`, ms | change | tokens and blocks equal to `tiled` | MLX peak above start, GiB: tiled / block / block-first |
|---|---:|---:|---:|---:|---:|---|---|
| 32K | 36.6 / 29.2 | 38.9 / 38.7 | +6% / +33% | 674 / 591 | +1744% / +1923% | yes | 0.27 / 0.01 / 0.01 |
| 262K | 254 / 249 | 303 / 305 | +19% / +22% | 5067 / 4633 | +1892% / +1759% | yes | 2.14 / 0.08 / 0.02 |
| 393K | 373 / 367 | 455 / 455 | +22% / +24% | 7612 / 6954 | +1941% / +1797% | yes | 3.09 / 0.11 / 0.03 |
| 524K | 483 / 493 | 601 / 604 | +24% / +22% | 8893 / 9928 | +1742% / +1913% | yes | 4.08 / 0.15 / 0.03 |
| 393K, 16 queries | 24.5 / 23.9 | 43.4 / 43.2 | +77% / +81% | 24.4 / 24.2 | -0% / +1% | yes | 0.20 / 0.02 / 0.20 | block-first took ["['tiled']"]

## 2,048 gathered candidate blocks per query (`experiments/m4_pro_gather_ab.py`'s `measure()`), device answered `Apple M4 Pro`

| capture | queries | general scorer, ms | `DEEPINFER_M4_PRO_GATHER=1`, ms | change | scores and ids equal | kernels called |
|---|---:|---:|---:|---:|---|---|
| 32K | 256 | 37.6 / 37.7 | 632 / 585 | +1582% / +1453% | yes | dense_block_scores, gather_four_blocks_kernel, radix_default, score_blocks_kernel |
| 262K | 256 | 39.3 / 39.1 | 656 / 598 | +1568% / +1427% | yes | dense_block_scores, gather_four_blocks_kernel, radix_default, score_blocks_kernel |
| 393K | 256 | 41.7 / 41.8 | 687 / 613 | +1545% / +1366% | yes | dense_block_scores, gather_four_blocks_kernel, radix_default, score_blocks_kernel |
| 524K | 256 | 42.2 / 42.0 | 607 / 665 | +1341% / +1482% | yes | dense_block_scores, gather_four_blocks_kernel, radix_default, score_blocks_kernel |
| 393K, 16 queries | 16 | 3.11 / 3.07 | 46.4 / 38.0 | +1393% / +1137% | yes | dense_block_scores, gather_four_blocks_kernel, radix_default, score_blocks_kernel |

# The two kernels with `DEEPINFER_SIMD_UNROLL=1` (`fix1.jsonl`, `fix2.jsonl`: the patched indexer of this change)

- run 1: Apple M1, 16 GiB, MLX 0.33.0, indexer SHA-1 `6611c8c6461e`, 6 trials per arm (12 in the gathered call), swap in use at start 272 MB
- run 2 (arms mirrored): Apple M1, 16 GiB, MLX 0.33.0, indexer SHA-1 `6611c8c6461e`, 6 trials per arm (12 in the gathered call), swap in use at start 272 MB

## The candidate-source call (token Top-512 and 2,048 candidate blocks), 256 queries, ms

| capture | `tiled` | `block` | `block` + wide reduce | block-first | block-first + unroll | block-first + unroll + wide reduce | unrolled against as is | unrolled against `tiled` | tokens and blocks equal to `tiled` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 32K | 36.7 / 37.5 | 38.6 / 38.6 | 32.3 / 32.3 | 616 / 587 | 67.8 / 67.7 | 61.8 / 61.7 | 9.1× / 8.7× | +85% / +81% | yes |
| 262K | 243 / 246 | 303 / 305 | 254 / 255 | 4453 / 4144 | 275 / 275 | 269 / 268 | 16.2× / 15.1× | +13% / +12% | yes |
| 393K | 377 / 356 | 452 / 456 | 377 / 379 | 7821 / 6432 | 393 / 392 | 392 / 384 | 19.9× / 16.4× | +4% / +10% | yes |
| 524K | 486 / 472 | 602 / 606 | 505 / 505 | 9573 / 8581 | 520 / 508 | 503 / 502 | 18.4× / 16.9× | +7% / +8% | yes |
| 393K, 16 queries | 23.8 / 23.4 | 43.1 / 42.8 | 38.1 / 37.7 | not taken at this size | | | | | yes |

MLX peak above the start of the call, GiB (largest over both runs):

| capture | `tiled` | `block` | block-first | block-first + unroll |
|---|---:|---:|---:|---:|
| 32K | 0.27 | 0.01 | 0.01 | 0.01 |
| 262K | 2.14 | 0.08 | 0.02 | 0.02 |
| 393K | 3.09 | 0.11 | 0.03 | 0.03 |
| 524K | 4.08 | 0.15 | 0.03 | 0.03 |
| 393K, 16 queries | 0.20 | 0.02 | 0.20 | 0.20 |

## 2,048 gathered candidate blocks per query (`score_candidate_blocks_topk`), device answered `Apple M4 Pro` for PR #27's kernel, ms

| capture | queries | general scorer | general + wide reduce | PR #27's kernel | PR #27's kernel + unroll | unrolled against as is | unrolled against general | score bits and ids equal |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 32K | 256 | 37.6 / 37.5 | 31.4 / 31.4 | 580 / 569 | 28.4 / 28.4 | 20.4× / 20.1× | -25% / -24% | yes |
| 262K | 256 | 38.7 / 39.0 | 32.8 / 33.2 | 710 / 555 | 29.4 / 29.9 | 24.2× / 18.6× | -24% / -23% | yes |
| 393K | 256 | 42.1 / 41.6 | 37.0 / 36.6 | 632 / 578 | 33.7 / 33.1 | 18.7× / 17.4× | -20% / -20% | yes |
| 524K | 256 | 42.8 / 42.5 | 37.7 / 37.5 | 630 / 578 | 34.2 / 33.9 | 18.4× / 17.1× | -20% / -20% | yes |
| 393K, 16 queries | 16 | 3.04 / 3.02 | 2.71 / 2.66 | 40.7 / 36.4 | 2.52 / 2.47 | 16.2× / 14.8× | -17% / -18% | yes |

# PR #20's `recompute` with `DEEPINFER_BLOCK_WIDE_REDUCE=1` in its two kernels (`recompute1.jsonl`, `recompute2.jsonl`)

- run 1: Apple M1, 16 GiB, MLX 0.33.0, indexer SHA-1 `c7b4d9a4289f`, 6 trials per arm, swap in use at start 264 MB
- run 2 (arms mirrored): Apple M1, 16 GiB, MLX 0.33.0, indexer SHA-1 `c7b4d9a4289f`, 6 trials per arm, swap in use at start 264 MB

## Dense Top-512 (`experiments/dosa_captured_ab.py`'s `measure()`), ms

| capture | `tiled` | `block` | `block` + option | `recompute` | `recompute` + option | option in `recompute` | `recompute` against `tiled`: as is → option | Top-512 equal to `tiled` and to capture | paths |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 32K | 27.5 / 27.4 | 37.4 / 37.4 | 31.0 / 31.0 | 27.5 / 27.5 | 27.5 / 27.4 | +0% / -0% | -0% / +0% → -0% / -0% | yes | ['tiled'] |
| 262K | 235 / 234 | 301 / 302 | 252 / 252 | 328 / 329 | 273 / 273 | -17% / -17% | +40% / +40% → +16% / +17% | yes | ['block_prescreen_recompute'] |
| 393K | 351 / 352 | 451 / 452 | 375 / 375 | 468 / 468 | 389 / 389 | -17% / -17% | +33% / +33% → +11% / +11% | yes | ['block_prescreen_recompute'] |
| 524K | 464 / 468 | 599 / 598 | 499 / 498 | 607 / 608 | 505 / 506 | -17% / -17% | +31% / +30% → +9% / +8% | yes | ['block_prescreen_recompute'] |
| 393K, 16 queries | 23.3 / 23.2 | 42.4 / 42.3 | 37.4 / 37.7 | 44.7 / 44.5 | 38.5 / 38.5 | -14% / -14% | +92% / +92% → +65% / +66% | yes | ['block_prescreen_recompute'] |

MLX peak above the start of the call, GiB (largest over both runs):

| capture | `tiled` | `block` | `recompute` | `recompute` + option |
|---|---:|---:|---:|---:|
| 32K | 0.27 | 0.01 | 0.27 | 0.27 |
| 262K | 2.16 | 0.10 | 0.05 | 0.05 |
| 393K | 3.14 | 0.14 | 0.06 | 0.06 |
| 524K | 4.15 | 0.19 | 0.08 | 0.08 |
| 393K, 16 queries | 0.25 | 0.06 | 0.05 | 0.05 |

## The steps of `recompute` (`recompute_stages.py`), 262K capture: 256 queries, 131,200 keys, 4,100 blocks of 32, 12 trials, indexer SHA-1 `c7b4d9a4289f`

| row | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `maxima` | 279 | 279–279 |  |
| `maxima_wide` | 232 | 232–232 | `maxima`: yes |
| `maxima_no_rounding` | 216 | 216–216 |  |
| `maxima_no_reduction` | 184 | 184–184 |  |
| `select_blocks` | 0.82 | 0.78–0.91 |  |
| `refine` | 42.4 | 42.3–42.5 |  |
| `refine_wide` | 34.7 | 34.6–34.8 | `refine`: yes |
| `select_keys` | 1.62 | 1.55–1.69 |  |
| `block` | 289 | 288–290 |  |
| `block_wide` | 238 | 238–238 | `block`: yes |
| `tiles` | 221 | 217–228 |  |
| `recompute` | 322 | 322–323 | `tiled_top512`: yes |
| `recompute_wide` | 267 | 267–268 | `recompute`: yes |
| `tiled_top512` | 223 | 222–224 |  |

The four steps add up to 324 ms (`recompute`: 322). Of the first pass, the head reduction is 34% and its two roundings per head 23%.

## The steps of `recompute` (`recompute_stages.py`), 393K capture: 256 queries, 196,736 keys, 6,148 blocks of 32, 12 trials, indexer SHA-1 `c7b4d9a4289f`

| row | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `maxima` | 419 | 419–419 |  |
| `maxima_wide` | 348 | 348–348 | `maxima`: yes |
| `maxima_no_rounding` | 324 | 324–324 |  |
| `maxima_no_reduction` | 275 | 275–276 |  |
| `select_blocks` | 1.02 | 0.83–1.73 |  |
| `refine` | 42.6 | 42.3–43.5 |  |
| `refine_wide` | 34.8 | 34.7–35.8 | `refine`: yes |
| `select_keys` | 1.75 | 1.56–3.45 |  |
| `block` | 434 | 431–457 |  |
| `block_wide` | 356 | 356–356 | `block`: yes |
| `tiles` | 334 | 325–386 |  |
| `recompute` | 462 | 462–463 | `tiled_top512`: yes |
| `recompute_wide` | 383 | 383–384 | `recompute`: yes |
| `tiled_top512` | 333 | 332–334 |  |

The four steps add up to 464 ms (`recompute`: 462). Of the first pass, the head reduction is 34% and its two roundings per head 23%.

## The steps of `recompute` (`recompute_stages.py`), 524K capture: 256 queries, 262,272 keys, 8,196 blocks of 32, 12 trials, indexer SHA-1 `c7b4d9a4289f`

| row | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `maxima` | 558 | 558–559 |  |
| `maxima_wide` | 464 | 464–464 | `maxima`: yes |
| `maxima_no_rounding` | 432 | 432–432 |  |
| `maxima_no_reduction` | 367 | 367–379 |  |
| `select_blocks` | 1.51 | 0.91–29.6 |  |
| `refine` | 42.8 | 42.4–43.1 |  |
| `refine_wide` | 35.1 | 34.8–35.5 | `refine`: yes |
| `select_keys` | 2.13 | 2.03–3.50 |  |
| `block` | 582 | 575–607 |  |
| `block_wide` | 475 | 474–475 | `block`: yes |
| `tiles` | 453 | 431–502 |  |
| `recompute` | 602 | 602–604 | `tiled_top512`: yes |
| `recompute_wide` | 500 | 500–500 | `recompute`: yes |
| `tiled_top512` | 443 | 441–451 |  |

The four steps add up to 605 ms (`recompute`: 602). Of the first pass, the head reduction is 34% and its two roundings per head 23%.

## `experiments/qwen_victim_sort_replay.py --slots 202 1618 3236` (Issue #12 #14, on by default), CPU

| slots | timed calls | naive, ms | cached, ms | speedup, round 1 / round 2 | exact |
|---:|---:|---:|---:|---:|---|
| 202 | 13625 | 993 / 989 | 388 / 391 | 2.56× / 2.53× | yes |
| 1618 | 8139 | 4898 / 4907 | 1340 / 1340 | 3.66× / 3.66× | yes |
| 3236 | 168 | 200 / 200 | 57 / 56 | 3.52× / 3.55× | yes |

## The loops over the 16 accumulators (`unroll_probe.py`), 262K capture: 256 queries, 131,200 keys, 2048 candidate blocks, 6 trials

| kernel | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `l20_scores` | 4155 | 4146–4190 |  |
| `l20_scores_unrolled` | 234 | 234–234 | `l20_scores`: yes |
| `l20_scores_d2` | 229 | 229–230 | `l20_scores`: yes |
| `four_blocks` | 573 | 568–578 |  |
| `four_blocks_unrolled` | 28.0 | 27.6–29.6 | `four_blocks`: yes |
| `four_blocks_d2` | 26.9 | 26.6–28.6 | `four_blocks`: yes |
| `general_gather` | 37.4 | 36.9–38.8 | `four_blocks`: yes |
| `block` | 294 | 288–305 |  |
| `tiles` | 233 | 216–259 |  |
| `m4_max_dense` | 195 | 195–195 | `block`: yes |

## The loops over the 16 accumulators (`unroll_probe.py`), 524K capture: 256 queries, 262,272 keys, 2048 candidate blocks, 6 trials

| kernel | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `l20_scores` | 8351 | 8337–8397 |  |
| `l20_scores_unrolled` | 467 | 466–467 | `l20_scores`: yes |
| `l20_scores_d2` | 458 | 458–459 | `l20_scores`: yes |
| `four_blocks` | 587 | 573–603 |  |
| `four_blocks_unrolled` | 27.9 | 27.6–28.4 | `four_blocks`: yes |
| `four_blocks_d2` | 26.9 | 26.6–27.3 | `four_blocks`: yes |
| `general_gather` | 37.3 | 37.0–37.7 | `four_blocks`: yes |
| `block` | 590 | 575–610 |  |
| `tiles` | 460 | 432–504 |  |
| `m4_max_dense` | 390 | 390–390 | `block`: yes |

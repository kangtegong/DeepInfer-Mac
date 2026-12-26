# The two kernels with `DEEPINFER_SIMD_UNROLL=1` (`fix1.jsonl`, `fix2.jsonl`: the patched indexer of this change)

- run 1: Apple M4, 24 GiB, MLX 0.33.0, indexer SHA-1 `6611c8c6461e`, 6 trials per arm (12 in the gathered call), swap in use at start 4160 MB
- run 2 (arms mirrored): Apple M4, 24 GiB, MLX 0.33.0, indexer SHA-1 `6611c8c6461e`, 6 trials per arm (12 in the gathered call), swap in use at start 4152 MB

## The candidate-source call (token Top-512 and 2,048 candidate blocks), 256 queries, ms

| capture | `tiled` | `block` | `block` + wide reduce | block-first | block-first + unroll | block-first + unroll + wide reduce | unrolled against as is | unrolled against `tiled` | tokens and blocks equal to `tiled` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 32K | 13.3 / 13.4 | 13.2 / 13.1 | 12.9 / 12.8 | 23.7 / 23.6 | 23.6 / 23.7 | 23.4 / 23.4 | 1.0× / 1.0× | +77% / +77% | yes |
| 262K | 105 / 105 | 104 / 104 | 101 / 101 | 98.5 / 98.5 | 98.6 / 98.7 | 98.2 / 98.5 | 1.0× / 1.0× | -6% / -6% | yes |
| 393K | 159 / 159 | 156 / 155 | 152 / 152 | 141 / 141 | 141 / 141 | 141 / 141 | 1.0× / 1.0× | -11% / -11% | yes |
| 524K | 212 / 212 | 207 / 207 | 202 / 202 | 184 / 184 | 184 / 184 | 183 / 183 | 1.0× / 1.0× | -13% / -13% | yes |
| 393K, 16 queries | 10.8 / 10.9 | 12.4 / 12.5 | 12.9 / 13.0 | not taken at this size | | | | | yes |

MLX peak above the start of the call, GiB (largest over both runs):

| capture | `tiled` | `block` | block-first | block-first + unroll |
|---|---:|---:|---:|---:|
| 32K | 0.27 | 0.01 | 0.01 | 0.01 |
| 262K | 2.14 | 0.08 | 0.02 | 0.02 |
| 393K | 3.09 | 0.11 | 0.03 | 0.03 |
| 524K | 4.09 | 0.15 | 0.03 | 0.03 |
| 393K, 16 queries | 0.20 | 0.02 | 0.20 | 0.20 |

## 2,048 gathered candidate blocks per query (`score_candidate_blocks_topk`), device answered `Apple M4 Pro` for PR #27's kernel, ms

| capture | queries | general scorer | general + wide reduce | PR #27's kernel | PR #27's kernel + unroll | unrolled against as is | unrolled against general | score bits and ids equal |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 32K | 256 | 12.9 / 12.9 | 12.5 / 12.6 | 10.7 / 10.7 | 10.7 / 10.7 | 1.0× / 1.0× | -17% / -17% | yes |
| 262K | 256 | 13.1 / 13.1 | 12.8 / 12.8 | 10.9 / 10.9 | 11.0 / 11.0 | 1.0× / 1.0× | -16% / -16% | yes |
| 393K | 256 | 13.0 / 13.1 | 12.8 / 12.8 | 11.0 / 11.0 | 11.0 / 11.0 | 1.0× / 1.0× | -16% / -16% | yes |
| 524K | 256 | 13.1 / 13.1 | 12.8 / 12.8 | 11.0 / 11.0 | 11.0 / 11.0 | 1.0× / 1.0× | -16% / -16% | yes |
| 393K, 16 queries | 16 | 1.09 / 1.09 | 1.07 / 1.08 | 0.95 / 0.98 | 0.95 / 0.97 | 1.0× / 1.0× | -13% / -11% | yes |

# PR #20's `recompute` with `DEEPINFER_BLOCK_WIDE_REDUCE=1` in its two kernels (`recompute1.jsonl`, `recompute2.jsonl`)

- run 1: Apple M4, 24 GiB, MLX 0.33.0, indexer SHA-1 `c7b4d9a4289f`, 6 trials per arm, swap in use at start 3936 MB
- run 2 (arms mirrored): Apple M4, 24 GiB, MLX 0.33.0, indexer SHA-1 `c7b4d9a4289f`, 6 trials per arm, swap in use at start 3936 MB

## Dense Top-512 (`experiments/dosa_captured_ab.py`'s `measure()`), ms

| capture | `tiled` | `block` | `block` + option | `recompute` | `recompute` + option | option in `recompute` | `recompute` against `tiled`: as is → option | Top-512 equal to `tiled` and to capture | paths |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 32K | 13.3 / 13.4 | 13.3 / 13.2 | 12.9 / 12.9 | 13.3 / 13.4 | 13.3 / 13.4 | +0% / +0% | +0% / -0% → +0% / +0% | yes | ['tiled'] |
| 262K | 101 / 102 | 102 / 102 | 99.4 / 99.4 | 110 / 110 | 107 / 107 | -3% / -2% | +8% / +7% → +5% / +5% | yes | ['block_prescreen_recompute'] |
| 393K | 154 / 155 | 152 / 152 | 149 / 149 | 157 / 158 | 153 / 153 | -3% / -3% | +2% / +2% → -1% / -1% | yes | ['block_prescreen_recompute'] |
| 524K | 206 / 206 | 203 / 203 | 198 / 199 | 205 / 205 | 200 / 200 | -3% / -3% | -0% / -0% → -3% / -3% | yes | ['block_prescreen_recompute'] |
| 393K, 16 queries | 10.6 / 10.5 | 12.2 / 12.2 | 12.8 / 12.7 | 11.8 / 11.8 | 12.3 / 12.3 | +5% / +5% | +11% / +12% → +17% / +17% | yes | ['block_prescreen_recompute'] |

MLX peak above the start of the call, GiB (largest over both runs):

| capture | `tiled` | `block` | `recompute` | `recompute` + option |
|---|---:|---:|---:|---:|
| 32K | 0.28 | 0.02 | 0.28 | 0.28 |
| 262K | 2.15 | 0.09 | 0.04 | 0.04 |
| 393K | 3.13 | 0.13 | 0.05 | 0.05 |
| 524K | 4.14 | 0.18 | 0.07 | 0.07 |
| 393K, 16 queries | 0.25 | 0.06 | 0.05 | 0.05 |

## The steps of `recompute` (`recompute_stages.py`), 262K capture: 256 queries, 131,200 keys, 4,100 blocks of 32, 12 trials, indexer SHA-1 `c7b4d9a4289f`

| row | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `maxima` | 95.6 | 95.6–95.7 |  |
| `maxima_wide` | 93.1 | 93.1–93.2 | `maxima`: yes |
| `maxima_no_rounding` | 91.6 | 91.6–91.7 |  |
| `maxima_no_reduction` | 83.9 | 83.9–84.0 |  |
| `select_blocks` | 0.42 | 0.40–0.43 |  |
| `refine` | 13.4 | 13.4–13.5 |  |
| `refine_wide` | 13.2 | 13.1–13.2 | `refine`: yes |
| `select_keys` | 0.84 | 0.77–0.88 |  |
| `block` | 96.8 | 96.7–96.8 |  |
| `block_wide` | 94.5 | 94.5–95.8 | `block`: yes |
| `tiles` | 97.5 | 97.4–99.1 |  |
| `recompute` | 109 | 109–109 | `tiled_top512`: yes |
| `recompute_wide` | 107 | 106–107 | `recompute`: yes |
| `tiled_top512` | 101 | 101–101 |  |

The four steps add up to 110 ms (`recompute`: 109). Of the first pass, the head reduction is 12% and its two roundings per head 4%.

## The loops over the 16 accumulators (`unroll_probe.py`), 262K capture: 256 queries, 131,200 keys, 2048 candidate blocks, 6 trials

| kernel | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `l20_scores` | 84.9 | 84.8–85.3 |  |
| `l20_scores_unrolled` | 85.0 | 84.9–85.1 | `l20_scores`: yes |
| `l20_scores_d2` | 82.2 | 82.0–82.4 | `l20_scores`: yes |
| `four_blocks` | 10.3 | 10.3–10.4 |  |
| `four_blocks_unrolled` | 10.3 | 10.3–10.4 | `four_blocks`: yes |
| `four_blocks_d2` | 9.99 | 9.95–9.99 | `four_blocks`: yes |
| `general_gather` | 12.4 | 12.4–12.6 | `four_blocks`: yes |
| `block` | 97.4 | 97.2–97.7 |  |
| `tiles` | 98.8 | 98.4–99.5 |  |
| `m4_max_dense` | 75.7 | 75.4–77.0 | `block`: yes |

## The loops over the 16 accumulators (`unroll_probe.py`), 524K capture: 256 queries, 262,272 keys, 2048 candidate blocks, 6 trials

| kernel | median, ms | range, ms | bits equal to |
|---|---:|---:|---|
| `l20_scores` | 170 | 170–170 |  |
| `l20_scores_unrolled` | 170 | 169–170 | `l20_scores`: yes |
| `l20_scores_d2` | 164 | 164–164 | `l20_scores`: yes |
| `four_blocks` | 10.4 | 10.4–10.5 |  |
| `four_blocks_unrolled` | 10.4 | 10.4–10.5 | `four_blocks`: yes |
| `four_blocks_d2` | 10.1 | 10.0–10.1 | `four_blocks`: yes |
| `general_gather` | 12.5 | 12.4–12.6 | `four_blocks`: yes |
| `block` | 195 | 195–196 |  |
| `tiles` | 198 | 197–199 |  |
| `m4_max_dense` | 151 | 151–168 | `block`: yes |

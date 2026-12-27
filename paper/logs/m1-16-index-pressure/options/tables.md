### Apple M1, 16 GiB, MLX 0.33.0, commit `f99a0a4`, `m4-layer2-262144.npz`, 2 runs of 6 trials (the second in mirrored order)

Median ms of each run. In brackets: against the same call with neither option.

| call | queries × keys | default path | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both | every output equals the default path's |
|---|---|---|---|---|---|---|---|
| `l20_block_first` | 256 × 131,200 | 254.72 / 250.60 | 4198.99 / 4192.95 | 274.41 / 274.68 (-93.5%) | 4191.21 / 4190.02 (-0.1%) | 267.23 / 267.09 (-93.6%) | yes |
| `dense_block` | 256 × 131,200 | 244.58 / 240.17 | 302.23 / 304.71 | 303.89 / 303.71 (+0.1%) | 254.09 / 253.72 (-16.3%) | 253.84 / 251.21 (-16.8%) | yes |
| `prescreen_recompute` | 256 × 131,200 | 242.70 / 235.75 | 323.25 / 324.48 | 324.55 / 324.47 (+0.2%) | 269.39 / 269.43 (-16.8%) | 269.41 / 268.67 (-16.9%) | yes |
| `gather_general` | 256 × 131,200 | 73.83 / 73.84 | 73.86 / 73.87 | 73.85 / 73.86 (-0.0%) | 61.66 / 61.67 (-16.5%) | 61.66 / 61.67 (-16.5%) | yes |
| `gather_four` | 256 × 131,200 | 73.89 / 73.86 | 1119.32 / 1128.65 | 56.14 / 56.11 (-95.0%) | 1120.63 / 1129.97 (+0.1%) | 56.09 / 56.18 (-95.0%) | yes |
| `gather_four_tail` | 8 × 131,197 | 4.10 / 4.21 | 34.43 / 36.05 | 2.31 / 2.54 (-93.1%) | 35.10 / 35.74 (+0.5%) | 2.25 / 2.50 (-93.3%) | yes |

Kernels each setting built:

| call | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both |
|---|---|---|---|---|
| `l20_block_first` | `l20_block_scores`, `score_blocks` | `l20_block_scores+unroll`, `score_blocks` | `l20_block_scores`, `score_blocks+wide` | `l20_block_scores+unroll`, `score_blocks+wide` |
| `dense_block` | `score_blocks` | `score_blocks` | `score_blocks+wide` | `score_blocks+wide` |
| `prescreen_recompute` | `refine_prescreen_32`, `score_max32_blocks` | `refine_prescreen_32`, `score_max32_blocks` | `refine_prescreen_32+wide`, `score_max32_blocks+wide` | `refine_prescreen_32+wide`, `score_max32_blocks+wide` |
| `gather_general` | `score_blocks` | `score_blocks` | `score_blocks+wide` | `score_blocks+wide` |
| `gather_four` | `gather_four_blocks` | `gather_four_blocks+unroll` | `gather_four_blocks` | `gather_four_blocks+unroll` |
| `gather_four_tail` | `gather_four_blocks+tail` | `gather_four_blocks+tail+unroll` | `gather_four_blocks+tail` | `gather_four_blocks+tail+unroll` |

### Apple M4, 24 GiB, MLX 0.33.0, commit `f99a0a4`, `m4-layer2-262144.npz`, 2 runs of 8 trials (the second in mirrored order)

Median ms of each run. In brackets: against the same call with neither option.

| call | queries × keys | default path | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both | every output equals the default path's |
|---|---|---|---|---|---|---|---|
| `l20_block_first` | 256 × 131,200 | 103.69 / 103.88 | 98.56 / 98.66 | 98.62 / 98.66 (+0.0%) | 98.16 / 98.55 (-0.3%) | 98.34 / 98.55 (-0.2%) | yes |
| `dense_block` | 256 × 131,200 | 103.46 / 103.72 | 104.13 / 103.76 | 103.83 / 103.80 (-0.1%) | 101.65 / 101.78 (-2.1%) | 101.93 / 101.75 (-2.0%) | yes |
| `prescreen_recompute` | 256 × 131,200 | 102.65 / 102.51 | 110.52 / 110.46 | 110.45 / 110.28 (-0.1%) | 107.66 / 107.89 (-2.5%) | 107.54 / 107.72 (-2.6%) | yes |
| `gather_general` | 256 × 131,200 | 25.22 / 25.18 | 25.27 / 25.22 | 25.25 / 25.27 (+0.1%) | 24.69 / 24.53 (-2.5%) | 24.72 / 24.62 (-2.3%) | yes |
| `gather_four` | 256 × 131,200 | 25.21 / 25.30 | 20.86 / 20.90 | 20.89 / 20.85 (-0.1%) | 20.87 / 20.91 (+0.0%) | 20.93 / 20.87 (+0.1%) | yes |
| `gather_four_tail` | 8 × 131,197 | 1.24 / 1.26 | 0.96 / 0.96 | 0.97 / 1.00 (+2.0%) | 0.96 / 0.98 (+0.5%) | 0.99 / 0.96 (+1.2%) | yes |

Kernels each setting built:

| call | neither | `SIMD_UNROLL=1` | `BLOCK_WIDE_REDUCE=1` | both |
|---|---|---|---|---|
| `l20_block_first` | `l20_block_scores`, `score_blocks` | `l20_block_scores+unroll`, `score_blocks` | `l20_block_scores`, `score_blocks+wide` | `l20_block_scores+unroll`, `score_blocks+wide` |
| `dense_block` | `score_blocks` | `score_blocks` | `score_blocks+wide` | `score_blocks+wide` |
| `prescreen_recompute` | `refine_prescreen_32`, `score_max32_blocks` | `refine_prescreen_32`, `score_max32_blocks` | `refine_prescreen_32+wide`, `score_max32_blocks+wide` | `refine_prescreen_32+wide`, `score_max32_blocks+wide` |
| `gather_general` | `score_blocks` | `score_blocks` | `score_blocks+wide` | `score_blocks+wide` |
| `gather_four` | `gather_four_blocks` | `gather_four_blocks+unroll` | `gather_four_blocks` | `gather_four_blocks+unroll` |
| `gather_four_tail` | `gather_four_blocks+tail` | `gather_four_blocks+tail+unroll` | `gather_four_blocks+tail` | `gather_four_blocks+tail+unroll` |


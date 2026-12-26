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

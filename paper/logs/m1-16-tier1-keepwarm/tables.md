Tier 1: experiments/dosa_captured_ab.py, 2 runs of the unchanged command, median ms per run

| capture | keys | queries | arm | median ms | peak MLX GiB | exact dense IDs | exact captured IDs |
|---|---:|---:|---|---|---:|---|---|
| m3-layer2-32768.npz | 16,512 | 256 | tiled | 27.7, 27.7 | 0.28 | True | True |
| m3-layer2-32768.npz | 16,512 | 256 | chunked | 27.8, 27.5 | 0.28 | True | True |
| m3-layer2-32768.npz | 16,512 | 256 | default | 27.9, 29.5 | 0.28 | True | True |
| m3-layer2-32768.npz | 16,512 | 256 | early | 27.7, 27.5 | 0.28 | True | True |
| m4-layer2-262144.npz | 131,200 | 256 | tiled | 234.3, 241.2 | 2.16 | True | True |
| m4-layer2-262144.npz | 131,200 | 256 | chunked | 259.3, 258.4 | 0.91 | True | True |
| m4-layer2-262144.npz | 131,200 | 256 | default | 235.6, 247.3 | 2.16 | True | True |
| m4-layer2-262144.npz | 131,200 | 256 | early | 234.3, 239.0 | 2.16 | True | True |
| m4-layer2-393216.npz | 196,736 | 256 | tiled | 352.0, 362.3 | 3.14 | True | True |
| m4-layer2-393216.npz | 196,736 | 256 | chunked | 386.0, 398.9 | 0.98 | True | True |
| m4-layer2-393216.npz | 196,736 | 256 | default | 352.0, 357.4 | 3.14 | True | True |
| m4-layer2-393216.npz | 196,736 | 256 | early | 353.2, 360.7 | 3.14 | True | True |
| m4-layer2-393216-coherent16.npz | 196,736 | 16 | tiled | 26.7, 26.7 | 0.25 | True | True |
| m4-layer2-393216-coherent16.npz | 196,736 | 16 | chunked | 28.4, 29.1 | 0.24 | True | True |
| m4-layer2-393216-coherent16.npz | 196,736 | 16 | default | 26.7, 26.8 | 0.25 | True | True |
| m4-layer2-393216-coherent16.npz | 196,736 | 16 | early | 37.4, 37.7 | 0.17 | True | True |
| m4-layer2-524288.npz | 262,272 | 256 | tiled | 469.2, 490.6 | 4.15 | True | True |
| m4-layer2-524288.npz | 262,272 | 256 | chunked | 505.6, 505.1 | 1.00 | True | True |
| m4-layer2-524288.npz | 262,272 | 256 | default | 469.2, 499.0 | 4.15 | True | True |
| m4-layer2-524288.npz | 262,272 | 256 | early | 471.2, 472.1 | 4.15 | True | True |

Tier 1, one row per capture (median ms, run 1 / run 2):

| capture | keys | queries | tiled ms | chunked ms | default ms | early ms | peak MLX GiB: tiled / chunked |
|---|---:|---:|---:|---:|---:|---:|---:|
| m3-layer2-32768 | 16,512 | 256 | 27.7 / 27.7 | 27.8 / 27.5 | 27.9 / 29.5 | 27.7 / 27.5 | 0.28 / 0.28 |
| m4-layer2-262144 | 131,200 | 256 | 234.3 / 241.2 | 259.3 / 258.4 | 235.6 / 247.3 | 234.3 / 239.0 | 2.16 / 0.91 |
| m4-layer2-393216 | 196,736 | 256 | 352.0 / 362.3 | 386.0 / 398.9 | 352.0 / 357.4 | 353.2 / 360.7 | 3.14 / 0.98 |
| m4-layer2-393216-coherent16 | 196,736 | 16 | 26.7 / 26.7 | 28.4 / 29.1 | 26.7 / 26.8 | 37.4 / 37.7 | 0.25 / 0.24 |
| m4-layer2-524288 | 262,272 | 256 | 469.2 / 490.6 | 505.6 / 505.1 | 469.2 / 499.0 | 471.2 / 472.1 | 4.15 / 1.00 |

40 capture-and-arm rows over 2 runs; exact dense IDs in all: True; exact captured IDs in all: True; trials per row: 4

This machine beside the published log:

| | M4 Air, published | kw-r1 | kw-r2 | kw-r3 | kw-long |
|---|---|---|---|---|---|
| regime 1: burst after 20 ms idle -> after GPU keep-warm, mean ms | 10.77 -> 3.51 (3.07x) | 7.88 -> 5.01 (1.57x) | 7.41 -> 4.84 (1.53x) | 6.60 -> 5.09 (1.30x) |  |
| regime 2: second-half burst, rest -> keep-warm, s | 1.031 -> 1.106 (+7.3%) | 1.621 -> 1.630 (+0.6%) | 1.552 -> 1.550 (-0.1%) | 1.615 -> 1.592 (-1.4%) | 1.606 -> 1.579 (-1.7%) |
| regime 2: last 8 bursts, rest -> keep-warm, s | 1.032 -> 1.118 (+8.3%) | 1.629 -> 1.635 (+0.4%) | 1.554 -> 1.577 (+1.5%) | 1.580 -> 1.622 (+2.7%) | 1.625 -> 1.647 (+1.3%) |
| regime 2: cycles per arm | 34 | 34 | 34 | 34 | 200 |
| regime 2: thermal samples not Nominal with keep-warm | 1 of 18 | 0 of 18 | 0 of 18 | 0 of 18 | 0 of 101 |

Keep-warm bench: scripts/bench_keepwarm_vs_slack.py

Regime 1, 20 ms gaps, 60 bursts per arm:

| run | idle between bursts: mean / p50 / p95 ms | GPU keep-warm between bursts | speedup |
|---|---|---|---:|
| kw-r1 | 7.88 / 7.89 / 8.34 | 5.01 / 4.92 / 5.59 | 1.57x |
| kw-r2 | 7.41 / 7.51 / 7.67 | 4.84 / 4.85 / 5.17 | 1.53x |
| kw-r3 | 6.60 / 7.27 / 7.77 | 5.09 / 4.67 / 8.32 | 1.30x |

Regime 2, 2.9 TFLOP bursts with 1.6 s waits:

| run | cycles per arm | arm | second-half mean s | last-8 mean s | median s | bursts under 1.62 s: count, median s | bursts over 1.62 s: count, median s | thermal state | chassis C start / max |
|---|---:|---|---:|---:|---:|---|---|---|---|
| kw-r1 | 34 | thermal_slack_rest | 1.6215 | 1.6289 | 1.620 | 17, 1.558 | 17, 1.686 | Nominal | 29.95 / 30.25 |
| kw-r1 | 34 | minimesh_gpu_keep_warm | 1.6304 | 1.6348 | 1.679 | 14, 1.549 | 20, 1.687 | Nominal | 30.45 / 31.05 |
| kw-r1 | | keep-warm vs rest | +0.55% | +0.36% | | | | | |
| kw-r2 | 34 | thermal_slack_rest | 1.5519 | 1.5542 | 1.551 | 33, 1.551 | 1, 1.686 | Nominal | 31.15 / 31.25 |
| kw-r2 | 34 | minimesh_gpu_keep_warm | 1.5505 | 1.5772 | 1.546 | 24, 1.530 | 10, 1.688 | Nominal | 31.35 / 31.75 |
| kw-r2 | | keep-warm vs rest | -0.09% | +1.48% | | | | | |
| kw-r3 | 34 | thermal_slack_rest | 1.6152 | 1.5802 | 1.614 | 17, 1.532 | 17, 1.675 | Nominal | 35.25 / 35.25 |
| kw-r3 | 34 | minimesh_gpu_keep_warm | 1.5922 | 1.6222 | 1.664 | 11, 1.528 | 23, 1.716 | Nominal | 34.65 / 34.45 |
| kw-r3 | | keep-warm vs rest | -1.42% | +2.66% | | | | | |
| kw-long | 200 | thermal_slack_rest | 1.6062 | 1.6247 | 1.544 | 155, 1.539 | 45, 1.683 | Nominal | 31.65 / 32.95 |
| kw-long | 200 | minimesh_gpu_keep_warm | 1.5787 | 1.6465 | 1.529 | 152, 1.528 | 48, 1.678 | Nominal | 33.15 / 36.35 |
| kw-long | | keep-warm vs rest | -1.71% | +1.34% | | | | | |

Regime 2, bursts of 1.62 s or more, by whether the script sampled telemetry just before the burst:

| run | arm | all bursts | after a telemetry sample | otherwise | bursts over 1.75 s |
|---|---|---:|---:|---:|---:|
| kw-r1 | thermal_slack_rest | 17 of 34 | 16 of 17 | 1 of 16 | 0 of 34 |
| kw-r1 | minimesh_gpu_keep_warm | 20 of 34 | 17 of 17 | 3 of 16 | 0 of 34 |
| kw-r2 | thermal_slack_rest | 1 of 34 | 1 of 17 | 0 of 16 | 0 of 34 |
| kw-r2 | minimesh_gpu_keep_warm | 10 of 34 | 10 of 17 | 0 of 16 | 0 of 34 |
| kw-r3 | thermal_slack_rest | 17 of 34 | 11 of 17 | 6 of 16 | 3 of 34 |
| kw-r3 | minimesh_gpu_keep_warm | 23 of 34 | 11 of 17 | 11 of 16 | 8 of 34 |
| kw-long | thermal_slack_rest | 45 of 200 | 39 of 100 | 6 of 99 | 0 of 200 |
| kw-long | minimesh_gpu_keep_warm | 48 of 200 | 29 of 100 | 19 of 99 | 11 of 200 |
| all | thermal_slack_rest | 80 of 302 | 67 of 151 | 13 of 147 | 3 of 302 |
| all | minimesh_gpu_keep_warm | 101 of 302 | 67 of 151 | 33 of 147 | 19 of 302 |

200-cycle run by quarter (50 cycles each):

| arm | cycles | median s | bursts under 1.62 s: count, median s | bursts over 1.62 s | bursts over 1.75 s | max s | chassis C |
|---|---|---:|---|---:|---:|---:|---|
| thermal_slack_rest | 0-49 | 1.537 | 47, 1.537 | 3 | 0 | 1.683 | 31.45-31.55 |
| thermal_slack_rest | 50-99 | 1.531 | 50, 1.531 | 0 | 0 | 1.541 | 31.55-32.15 |
| thermal_slack_rest | 100-149 | 1.559 | 31, 1.556 | 19 | 0 | 1.695 | 32.15-32.45 |
| thermal_slack_rest | 150-199 | 1.565 | 27, 1.557 | 23 | 0 | 1.697 | 32.65-32.95 |
| minimesh_gpu_keep_warm | 0-49 | 1.546 | 32, 1.530 | 18 | 5 | 1.916 | 33.05-33.55 |
| minimesh_gpu_keep_warm | 50-99 | 1.527 | 50, 1.527 | 0 | 0 | 1.533 | 33.55-34.85 |
| minimesh_gpu_keep_warm | 100-149 | 1.530 | 36, 1.528 | 14 | 3 | 1.830 | 34.85-35.85 |
| minimesh_gpu_keep_warm | 150-199 | 1.530 | 34, 1.528 | 16 | 3 | 1.819 | 35.85-36.35 |

Whole-board power (AppleSmartBattery PowerTelemetryData, one-minute means inside each arm):

| run | arm | arm length s | one-minute means W | mean W | chassis C at arm start / end |
|---|---|---:|---|---:|---|
| kw-long | thermal_slack_rest | 645 | 11.6, 11.6, 11.6, 11.2, 11.1, 12.8, 12.1, 12.4, 12.9 | 11.9 | 31.65 / 32.95 |
| kw-long | minimesh_gpu_keep_warm | 644 | 19.8, 19.4, 19.6, 19.6, 19.2, 19.3, 19.3, 19.3, 19.4 | 19.4 | 33.15 / 36.35 |
| kw-r1 | thermal_slack_rest | 111 | - | - | 29.95 / 30.25 |
| kw-r1 | minimesh_gpu_keep_warm | 112 | 19.7 | 19.7 | 30.45 / 31.05 |
| kw-r2 | thermal_slack_rest | 109 | - | - | 31.15 / 31.05 |
| kw-r2 | minimesh_gpu_keep_warm | 110 | - | - | 31.35 / 31.75 |


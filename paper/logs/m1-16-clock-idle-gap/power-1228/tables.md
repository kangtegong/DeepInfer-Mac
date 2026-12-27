Both passes:

| arm | decode tok/s, pass 1 / 2 | board W, pass 1 / 2 | J per token, pass 1 / 2 | both passes: decode tok/s | board W | J per token |
|---|---|---|---|---:|---:|---:|
| unset | 7.46 / 7.52 | 6.8 / 6.5 | 0.95 / 0.89 | 7.49 | 6.65 | 0.92 |
| `DEEPINFER_KEEP_WARM=1` | 12.51 / 12.42 | 10.8 / 10.9 | 0.91 / 0.93 | 12.47 (+66%) | 10.84 (+63%) | 0.92 (-0%) |

Every arm, in the order it ran. Each starts 180 s after the one before it ended (or after the pass began), fills the expert cache with one round of the six prompts, then is timed for 300 s plus the request in flight:

| pass | arm | timed s | requests | tokens | decode tok/s | tokens per wall s | one-minute board W | mean W | J per token | board W in the rest before | chassis °C, start → end | thermal state | compute thread GHz | busy cores, this process |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|---:|---:|
| p1 | unset | 321 | 9 | 2304 | 7.46 | 7.17 | 6.8, 6.8, 7.0, 6.6 | 6.8 | 0.95 | 2.8, 2.8 | 25.85 → 26.45 | Nominal | 1.27 | 0.62 |
| p1 | `DEEPINFER_KEEP_WARM=1` | 303 | 14 | 3584 | 12.51 | 11.84 | 10.7, 10.8, 10.8, 10.8 | 10.8 | 0.91 | 2.9, 2.7 | 26.55 → 27.95 | Nominal | 3.09 | 0.37 |
| p2 | `DEEPINFER_KEEP_WARM=1` | 305 | 14 | 3584 | 12.42 | 11.76 | 11.2, 10.9, 10.9, 10.6 | 10.9 | 0.93 | 2.9, 2.8 | 27.85 → 29.05 | Nominal | 3.09 | 0.37 |
| p2 | unset | 317 | 9 | 2304 | 7.52 | 7.28 | 6.6, 6.3, 6.4, 6.7 | 6.5 | 0.89 | 2.8, 2.8 | 28.55 → 28.55 | Nominal | 1.27 | 0.62 |

Checks:

- requests: 70 in 4 arms; tokens per request: [256]
- token sequences per prompt across every arm and pass: {'explain': 1, 'story': 1, 'code': 1, 'zh': 1, 'science': 1, 'history': 1}
- swap growth per arm, MB: [0.0, 0.0, 0.0, 0.0]; guards tripped: 0
- peak MLX GiB per arm: [9.84, 9.84, 9.84, 9.84]
- helper the engine reported per arm: [('p1', 'off', False), ('p1', 'tick', 'tick'), ('p2', 'tick', 'tick'), ('p2', 'off', False)]

Other work on the Mac during each timed phase (15-second samples of `ps`, % of one core, median / highest):

| pass | arm | samples | mediaanalysisd | spotlightknowledged | mds_stores | every other process | this process |
|---|---|---:|---|---|---|---|---|
| p1 | unset | 21 | 92 / 100 | 0 / 1 | 25 / 57 | 7 / 147 | 66 / 85 |
| p1 | `DEEPINFER_KEEP_WARM=1` | 20 | 85 / 95 | 0 / 0 | 34 / 69 | 7 / 57 | 35 / 42 |
| p2 | `DEEPINFER_KEEP_WARM=1` | 21 | 83 / 104 | 0 / 0 | 35 / 55 | 7 / 67 | 37 / 42 |
| p2 | unset | 21 | 80 / 105 | 0 / 0 | 27 / 64 | 6 / 33 | 65 / 84 |


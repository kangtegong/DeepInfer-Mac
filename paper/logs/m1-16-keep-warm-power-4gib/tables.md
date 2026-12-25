Both passes together:

| arm | decode tok/s | tokens per wall s | board W | W above the idle board | J per token | J per token above idle |
|---|---:|---:|---:|---:|---:|---:|
| off | 7.19 | 6.78 | 11.55 | 7.64 | 1.70 | 1.13 |
| read | 7.61 (+6%) | 7.14 (+5%) | 13.44 (+16%) | 9.53 (+25%) | 1.88 (+11%) | 1.33 (+18%) |
| spin | 7.58 (+5%) | 7.12 (+5%) | 14.82 (+28%) | 10.91 (+43%) | 2.08 (+22%) | 1.53 (+36%) |

Idle board before the first arm of each pass: 3.5, 3.5, 4.7 W (one-minute means), mean 3.9 W.

Timed phase of every arm (expert cache kept across requests, after one fill round of the six prompts):

| pass | arm | requests | tokens | decode tok/s | tokens per wall s | compute thread GHz on P cores | busy cores, whole process | expert misses | one-minute board W | mean W | J per token | thermal | chassis C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| p1 | off | 8 | 2048 | 7.16 | 6.76 | 2.48 | 0.40 | 92806 | 9.9, 10.5, 13.9, 11.1 | 11.4 | 1.68 | Nominal | 29.35 -> 30.55 |
| p1 | read | 9 | 2304 | 7.62 | 7.15 | 3.04 | 0.40 | 110282 | 12.4, 13.2, 12.5, 13.5 | 12.9 | 1.81 | Nominal | 31.15 -> 32.25 |
| p1 | spin | 9 | 2304 | 7.59 | 7.13 | 3.02 | 0.78 | 106658 | 13.8, 15.1, 15.2, 15.6 | 14.9 | 2.09 | Nominal | 33.05 -> 33.85 |
| p2 | spin | 9 | 2304 | 7.57 | 7.12 | 3.02 | 0.78 | 106308 | 14.3, 14.7, 14.9, 15.0 | 14.7 | 2.07 | Nominal | 33.15 -> 34.15 |
| p2 | read | 9 | 2304 | 7.60 | 7.14 | 2.97 | 0.41 | 108270 | 14.6, 14.6, 13.1, 13.6 | 14.0 | 1.96 | Nominal | 34.45 -> 34.85 |
| p2 | off | 8 | 2048 | 7.23 | 6.81 | 2.60 | 0.39 | 90922 | 10.1, 11.9, 12.4, 12.5 | 11.7 | 1.72 | Nominal | 34.15 -> 33.85 |

Checks:

- requests: 88 in 6 arms; tokens per request: [256]
- one token sequence per prompt across every arm and pass: {'explain': True, 'story': True, 'code': True, 'zh': True, 'science': True, 'history': True}
- swap growth per arm, MB: [0.0, 0.0, 0.0, 0.0, -24.0, 0.0]; guards tripped: 0
- peak MLX GiB per arm: [4.84, 4.84, 4.84, 4.84, 4.84, 4.84]
- keep-warm mode the engine reported per arm: [('p1', 'off', False), ('p1', 'read', 'read'), ('p1', 'spin', 'spin'), ('p2', 'off', False), ('p2', 'read', 'read'), ('p2', 'spin', 'spin')]

Other work on the machine during each timed phase (10-second samples of `ps`, CPU % of one core, median / highest):

| pass | arm | samples | spotlightknowledged | mediaanalysisd | busiest other process |
|---|---|---:|---|---|---|
| p1 | off | 30 | 99 / 100 | 0 / 44 | 1 / 90 |
| p1 | read | 32 | 100 / 100 | 0 / 44 | 2 / 83 |
| p1 | spin | 32 | 0 / 31 | 176 / 200 | 9 / 37 |
| p2 | spin | 32 | 0 / 0 | 126 / 182 | 10 / 41 |
| p2 | read | 32 | 0 / 0 | 171 / 200 | 18 / 75 |
| p2 | off | 30 | 0 / 0 | 164 / 206 | 21 / 55 |


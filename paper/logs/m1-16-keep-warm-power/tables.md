Both passes together:

| arm | decode tok/s | tokens per wall s | board W | W above the idle board | J per token | J per token above idle |
|---|---:|---:|---:|---:|---:|---:|
| off | 7.35 | 7.12 | 7.49 | 4.02 | 1.05 | 0.56 |
| read | 12.43 (+69%) | 11.76 (+65%) | 13.25 (+77%) | 9.78 (+143%) | 1.13 (+7%) | 0.83 (+47%) |
| spin | 12.22 (+66%) | 11.57 (+63%) | 14.02 (+87%) | 10.55 (+163%) | 1.21 (+15%) | 0.91 (+62%) |

Idle board before the first arm of each pass: 3.6, 3.4 W (one-minute means), mean 3.5 W.

Timed phase of every arm (expert cache kept across requests, after one fill round of the six prompts):

| pass | arm | requests | tokens | decode tok/s | tokens per wall s | compute thread GHz on P cores | busy cores, whole process | expert misses | one-minute board W | mean W | J per token | thermal | chassis C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| p1 | off | 9 | 2304 | 7.29 | 7.06 | 1.27 | 0.64 | 14859 | 9.3, 7.7, 7.0, 7.4 | 7.9 | 1.11 | Nominal | 29.75 -> 30.25 |
| p1 | read | 14 | 3584 | 12.40 | 11.73 | 3.03 | 0.42 | 23347 | 13.0, 13.3, 13.2, 13.3 | 13.2 | 1.13 | Nominal | 31.05 -> 32.35 |
| p1 | spin | 14 | 3584 | 12.22 | 11.57 | 3.08 | 0.95 | 23782 | 13.9, 14.2, 13.9, 14.0 | 14.0 | 1.21 | Nominal | 32.65 -> 33.65 |
| p2 | spin | 14 | 3584 | 12.22 | 11.57 | 3.07 | 0.95 | 23732 | 14.3, 13.9, 14.0, 14.0, 14.0 | 14.0 | 1.21 | Nominal | 32.25 -> 33.65 |
| p2 | read | 14 | 3584 | 12.46 | 11.79 | 3.03 | 0.42 | 23263 | 13.2, 13.3, 13.2, 13.4 | 13.3 | 1.13 | Nominal | 33.55 -> 34.05 |
| p2 | off | 9 | 2304 | 7.42 | 7.18 | 1.26 | 0.63 | 15049 | 7.2, 7.3, 6.9, 7.1 | 7.1 | 0.99 | Nominal | 33.35 -> 32.55 |

Checks:

- requests: 110 in 6 arms; tokens per request: [256]
- one token sequence per prompt across every arm and pass: {'explain': True, 'story': True, 'code': True, 'zh': True, 'science': True, 'history': True}
- swap growth per arm, MB: [-8.0, 0.0, 0.0, -8.0, 0.0, 0.0]; guards tripped: 0
- peak MLX GiB per arm: [9.84, 9.84, 9.84, 9.84, 9.84, 9.84]
- keep-warm mode the engine reported per arm: [('p1', 'off', False), ('p1', 'read', 'read'), ('p1', 'spin', 'spin'), ('p2', 'off', False), ('p2', 'read', 'read'), ('p2', 'spin', 'spin')]

Other work on the machine during each timed phase (10-second samples of `ps`, CPU % of one core, median / highest):

| pass | arm | samples | spotlightknowledged | mediaanalysisd | busiest other process |
|---|---|---:|---|---|---|
| p1 | off | 33 | 99 / 100 | 0 / 57 | 1 / 44 |
| p1 | read | 30 | 99 / 100 | 0 / 20 | 1 / 25 |
| p1 | spin | 30 | 100 / 100 | 0 / 0 | 1 / 25 |
| p2 | spin | 31 | 99 / 100 | 0 / 0 | 1 / 61 |
| p2 | read | 31 | 94 / 100 | 0 / 0 | 1 / 18 |
| p2 | off | 32 | 100 / 100 | 0 / 0 | 1 / 36 |


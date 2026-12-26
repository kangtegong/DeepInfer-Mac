Both passes together:

| arm | decode tok/s | tokens per wall s | board W | W above the idle board | J per token | J per token above idle |
|---|---:|---:|---:|---:|---:|---:|
| off | 7.84 | 7.57 | 7.48 | 4.61 | 0.99 | 0.61 |
| tick | 12.33 (+57%) | 11.67 (+54%) | 11.67 (+56%) | 8.80 (+91%) | 1.00 (+1%) | 0.75 (+24%) |
| read | 12.51 (+60%) | 11.83 (+56%) | 13.22 (+77%) | 10.35 (+124%) | 1.12 (+13%) | 0.87 (+44%) |

Idle board before the first arm of each pass: 2.8, 2.9 W (one-minute means), mean 2.9 W.

Timed phase of every arm (expert cache kept across requests, after one fill round of the six prompts):

| pass | arm | requests | tokens | decode tok/s | tokens per wall s | compute thread GHz on P cores | busy cores, whole process | expert misses | one-minute board W | mean W | J per token | thermal | chassis C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| p1 | off | 9 | 2304 | 7.45 | 7.21 | 1.25 | 0.63 | 15078 | 6.1, 6.6, 6.4, 6.4 | 6.4 | 0.89 | Nominal | 26.05 -> 26.65 |
| p1 | tick | 14 | 3584 | 12.57 | 11.89 | 3.09 | 0.37 | 24365 | 10.8, 10.9, 10.8, 10.9 | 10.9 | 0.91 | Nominal | 27.05 -> 28.35 |
| p1 | read | 14 | 3584 | 12.51 | 11.83 | 3.03 | 0.42 | 23315 | 13.8, 14.1, 13.5, 13.3 | 13.7 | 1.16 | Nominal | 28.75 -> 30.35 |
| p2 | read | 14 | 3584 | 12.52 | 11.84 | 3.04 | 0.42 | 23486 | 12.7, 12.8, 12.7, 12.9 | 12.8 | 1.08 | Nominal | 29.95 -> 31.05 |
| p2 | tick | 14 | 3584 | 12.09 | 11.46 | 3.03 | 0.37 | 23567 | 11.9, 12.7, 12.6, 12.8 | 12.5 | 1.09 | Nominal | 31.05 -> 31.55 |
| p2 | off | 10 | 2560 | 8.24 | 7.94 | 1.28 | 0.63 | 16532 | 8.6, 8.7, 8.4, 8.5 | 8.6 | 1.08 | Nominal | 31.35 -> 31.15 |

Checks:

- requests: 111 in 6 arms; tokens per request: [256]
- one token sequence per prompt across every arm and pass: {'explain': True, 'story': True, 'code': True, 'zh': True, 'science': True, 'history': True}
- swap growth per arm, MB: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; guards tripped: 0
- peak MLX GiB per arm: [9.84, 9.84, 9.84, 9.84, 9.84, 9.84]
- keep-warm mode the engine reported per arm: [('p1', 'off', False), ('p1', 'read', 'read'), ('p1', 'tick', 'tick'), ('p2', 'off', False), ('p2', 'read', 'read'), ('p2', 'tick', 'tick')]


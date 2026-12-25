| cache GiB | wired limit | first token s | prefill CPU user s | prefill CPU system s | prefill peak MLX GiB | swap-outs | compressions | decode tok/s | output |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 7.5 | off | 137.7 | 3.0 | 13.3 | 10.02 | 0 | 33,502 | 5.28 | correct |
| 7.5 | off | 137.3 | 2.7 | 13.4 | 10.02 | 0 | 9,096 | 5.34 | correct |
| 7.5 | on | 137.4 | 3.0 | 14.0 | 10.02 | 0 | 5,526 | 5.27 | correct |
| 7.5 | on | 137.7 | 2.9 | 13.9 | 10.02 | 0 | 6,680 | 5.33 | correct |
| 4 | on | 96.4 | 3.0 | 13.2 | 6.52 | 0 | 0 | 4.44 | correct |

| keep-warm | wired limit | decode tok/s, mean of 6 prompts, per invocation | peak MLX GiB |
|---|---|---|---:|
| off | off | 8.00, 7.94 | 9.82 |
| off | on | 8.01, 7.87 | 9.82 |
| read | off | 12.26, 12.51 | 9.82 |
| read | on | 12.25, 12.29 | 9.82 |

distinct output token sets across the eight invocations: 1

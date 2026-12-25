| prompt tokens | cache GiB | KV | path | prefill chunk | first token s | SSD read in prefill GB | prefill peak MLX GiB | decode tok/s | swap-outs in prefill | output |
|---:|---:|---|---|---|---|---:|---:|---|---|---|
| 8,266 | 4 | BF16 | `Backend.generate` | whole prompt | 95.8, 96.7 | 12.0 | 6.52 | 4.34, 4.25 | 0, 0 | correct |
| 8,266 | 4 | BF16 | worker | 256 | 169.7, 170.9 | 76.1 | 6.33 | 4.60, 4.61 | 0, 0 | correct |
| 8,266 | 4 | Q8 | worker | 256 | 162.8 | 76.1 | 6.33 | 3.85 | 0 | correct |
| 8,266 | 4 | BF16 | worker | 2048 | 124.1, 124.7 | 25.2 | 6.45 | 4.58, 4.52 | 0, 0 | correct |
| 8,266 | 4 | Q8 | worker | 2048 | 120.8 | 25.2 | 6.45 | 3.76 | 0 | correct |
| 34,786 | 3 | BF16 | `Backend.generate` | whole prompt | 552.3, 551.4 | 12.1 | 11.01 | 2.31, 2.28 | 27128, 2644 | correct |
| 34,786 | 3 | BF16 | worker | 2048 | 685.1 | 73.5 | 10.29 | 2.24 | 21096 | correct |
| 34,786 | 3 | Q8 | worker | 2048 | 700.1, 697.9 | 73.5 | 10.29 | 1.99, 1.96 | 0, 0 | correct |

distinct output token sequences per prompt length: {8266: 1, 34786: 1}

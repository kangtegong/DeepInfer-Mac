### 24 new tokens; four requests stop after 8 and are replaced by requests of 12

Apple M1, 16 GiB, macOS 15.6.1, MLX 0.33.0, engine 65afe4eebefb, expert cache 4 GiB, Q8 KV; 16 requests at once through the HTTP app. Runs in the order shown.

| `DEEPINFER_Q8_KEEP_HOLES` | exchange s | tok/s | guard answers | rows leave (16 → 12): MB copied / ms | refill (12 → 16): MB copied / ms | later departures: MB copied / ms | server `contiguous_kv_copy_bytes`, MB | `peak_contiguous_kv_bytes`, MB | peak MLX bytes | swap growth MB |
|---|---:|---:|---|---|---|---|---:|---:|---:|---:|
| unset | 23.7 | 15.53 | no | 26.8 / 131.6 | 28.1 / 28.3 | 0.0 / 0.3 | 56.6 | 56.6 | 5,384,083,268 | 0 |
| 1 | 23.8 | 15.46 | yes, yes, yes, no | 0.0 / 0.6 | 0.0 / 17.7 | 33.7 / 15.1 | 35.5 | 56.6 | 5,384,083,268 | 0 |
| 1 | 23.5 | 15.66 | yes, yes, yes, no | 0.0 / 0.8 | 0.0 / 16.2 | 33.7 / 14.3 | 35.5 | 56.6 | 5,384,083,268 | 0 |
| unset | 23.9 | 15.37 | no | 26.8 / 24.7 | 28.1 / 28.2 | 0.0 / 0.3 | 56.6 | 56.6 | 5,384,083,268 | 0 |

Responses: 20 per run, the same text in every run; every one ends at its token budget: True. Rows in the wave at most 16, refills 4.

### 128 new tokens; four requests stop after 48 and are replaced by requests of 64

Apple M1, 16 GiB, macOS 15.6.1, MLX 0.33.0, engine 65afe4eebefb, expert cache 4 GiB, Q8 KV; 16 requests at once through the HTTP app. Runs in the order shown.

| `DEEPINFER_Q8_KEEP_HOLES` | exchange s | tok/s | guard answers | rows leave (16 → 12): MB copied / ms | refill (12 → 16): MB copied / ms | later departures: MB copied / ms | server `contiguous_kv_copy_bytes`, MB | `peak_contiguous_kv_bytes`, MB | peak MLX bytes | swap growth MB |
|---|---:|---:|---|---|---|---|---:|---:|---:|---:|
| unset | 78.5 | 25.27 | no | 53.3 / 28.7 | 54.6 / 37.0 | 0.0 / 0.4 | 267.7 | 169.9 | 5,440,865,272 | 0 |
| 1 | 78.4 | 25.30 | yes, yes, yes, no | 0.0 / 0.9 | 0.0 / 17.8 | 97.0 / 70.9 | 256.7 | 169.9 | 5,447,950,564 | 0 |
| 1 | 77.9 | 25.46 | yes, yes, yes, no | 0.0 / 0.8 | 0.0 / 17.5 | 97.0 / 31.9 | 256.7 | 169.9 | 5,447,950,564 | 0 |
| unset | 78.8 | 25.18 | no | 53.3 / 31.0 | 54.6 / 35.1 | 0.0 / 0.3 | 267.7 | 169.9 | 5,440,848,968 | 0 |

Responses: 20 per run, the same text in every run; every one ends at its token budget: True. Rows in the wave at most 16, refills 4.


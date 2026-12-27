Apple M1, 16 GiB, macOS 15.6.1, MLX 0.33.0, `qwen_server.py` 029b0e004e58; Q8, expert cache 4 GiB, a 8,266-token prompt, `--compact-rows 16`; the short request (14 prompt tokens, 8 new tokens) arrives just after the call whose chunk starts at token 2,048 has begun.

| `--prefill-chunk` | short request | chunk in flight when it arrives: tokens | s it waits for that chunk | its first token, s after arrival | its last token, s after arrival | long request: first token s | calls to `advance` | swap growth MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| not set | arrives | 2048 | 26.2 | 28.9 | 66.2 | 135.0 | 27 | 0 |
| 256 | arrives | 256 | 4.7 | 7.2 | 42.5 | 163.2 | 48 | 0 |
| 256 | arrives | 256 | 4.7 | 7.2 | 42.4 | 165.9 | 48 | 0 |
| not set | arrives | 2048 | 26.3 | 28.9 | 66.4 | 135.3 | 27 | 0 |
| not set | none | – | – | – | – | 119.7 | 20 | 0 |
| 256 | none | – | – | – | – | 162.8 | 48 | 0 |

Distinct outputs over the 6 runs: long request 1, short request 1.

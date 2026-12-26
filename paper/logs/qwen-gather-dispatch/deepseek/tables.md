# DeepSeek-V4.1-Flash, layers 0–9, real weights: one 4,096-token prefill chunk on the M4

Printed by `tables.py` from `d2.jsonl` and `d2b.jsonl`. `window`: every launch that would miss MLX's batched
kernel is handed its slot span as a view, or its slots gathered, by a wrapper around `_slab_ffn` (`ds_prefill.py`).

The miss column counts those launches in both modes. Engine at `cfabcb3`, unmodified; MLX 0.33.0; download of the
remaining layers stopped during the runs. Engram rows are zeros, as in `scripts/decode_speed.py`, except the 2,000
cached for another text, so layer 0 is the full model and later layers run without the Engram term.

| `--cache-gb` | launches | slots per layer | pairs | pairs that miss the batched kernel as is | passes | chunk, s | tok/s | wait for the SSD, s | experts read, GB | logits (sha256, 16 hex) | argmax |
|---|---|---|---:|---:|---:|---|---|---|---:|---|---:|
| 4 | as is | 151 / 110 | 238,477 | 1.3 % | 4 | 24.4–25.6 | 160.1–167.7 | 12.1–12.3 | 46.7 | 52e36ed36625ea8b | 105273 |
| 4 | window | 151 / 110 | 239,700 | 1.0 % | 4 | 24.2–25.7 | 159.2–169.3 | 12.2–12.4 | 46.8 | 398f113faa9a804d | 105273 |
| 8 | as is | 323 / 228 | 239,773 | 37.2 % | 5 | 27.6–30.8 | 132.9–148.3 | 6.2–7.1 | 46.8 | b7696fcb7e49dec3 | 105273 |
| 8 | window | 323 / 228 | 239,700 | 35.1 % | 4 | 24.6–25.6 | 160.1–166.5 | 12.3–12.6 | 46.8 | 398f113faa9a804d | 105273 |

## Every pass

| file | arm | `--cache-gb` | launches | pass | chunk, s | wait for the SSD, s | logits | note |
|---|---:|---|---|---:|---:|---:|---|---|
| `d2.jsonl` | 0 | 8 | as is | 0 | 29.16 | 6.56 | b7696fcb7e49dec3 |  |
| `d2.jsonl` | 0 | 8 | as is | 1 | 28.28 | 7.03 | b7696fcb7e49dec3 |  |
| `d2.jsonl` | 1 | 8 | window | 0 | 25.30 | 12.34 | 398f113faa9a804d |  |
| `d2.jsonl` | 1 | 8 | window | 1 | 24.60 | 12.55 | 398f113faa9a804d |  |
| `d2.jsonl` | 2 | 4 | as is | 0 | 25.58 | 12.34 | 52e36ed36625ea8b |  |
| `d2.jsonl` | 2 | 4 | as is | 1 | 24.67 | 12.12 | 52e36ed36625ea8b |  |
| `d2.jsonl` | 3 | 4 | window | 0 | 25.72 | 12.25 | 398f113faa9a804d |  |
| `d2.jsonl` | 3 | 4 | window | 1 | 24.38 | 12.35 | 398f113faa9a804d |  |
| `d2.jsonl` | 4 | 4 | window | 0 | 25.57 | 12.19 | 398f113faa9a804d |  |
| `d2.jsonl` | 4 | 4 | window | 1 | 24.20 | 12.39 | 398f113faa9a804d |  |
| `d2.jsonl` | 5 | 4 | as is | 0 | 25.55 | 12.06 | 52e36ed36625ea8b |  |
| `d2.jsonl` | 5 | 4 | as is | 1 | 24.43 | 12.22 | 52e36ed36625ea8b |  |
| `d2.jsonl` | 6 | 8 | window | 0 | 25.59 | 12.35 | 398f113faa9a804d |  |
| `d2.jsonl` | 6 | 8 | window | 1 | 25.01 | 12.62 | 398f113faa9a804d |  |
| `d2.jsonl` | 7 | 8 | as is | 0 | 29.12 | 6.73 | b7696fcb7e49dec3 | overlapped a 4 s test of another script; not in the ranges |
| `d2.jsonl` | 7 | 8 | as is | 1 | 28.78 | 6.23 | b7696fcb7e49dec3 |  |
| `d2b.jsonl` | 0 | 8 | as is | 0 | 30.83 | 7.07 | b7696fcb7e49dec3 |  |
| `d2b.jsonl` | 0 | 8 | as is | 1 | 27.63 | 6.77 | b7696fcb7e49dec3 |  |

## By layer at 8 GiB, as is (second pass of the first arm)

| layer | pairs | on the batched kernel | would be with its slot span | with its slots gathered | miss |
|---|---:|---:|---:|---:|---:|
| L00 | 24,559 | 7,827 | 15,635 | 1,097 | 68 % |
| L01 | 23,692 | 12,714 | 10,978 | 0 | 46 % |
| L02 | 24,576 | 9,831 | 14,745 | 0 | 60 % |
| L03 | 24,021 | 13,547 | 10,474 | 0 | 44 % |
| L04 | 23,094 | 16,196 | 6,898 | 0 | 30 % |
| L05 | 24,051 | 19,192 | 4,859 | 0 | 20 % |
| L06 | 23,462 | 18,621 | 4,841 | 0 | 21 % |
| L07 | 23,699 | 20,009 | 3,690 | 0 | 16 % |
| L08 | 24,576 | 13,035 | 11,541 | 0 | 47 % |
| L09 | 24,043 | 19,567 | 4,476 | 0 | 19 % |

Pairs per launch, 10th / 50th / 90th percentile: 689 / 1069 / 2069. Pairs of groups under 32 rows per expert, on the per-expert path: 5,987.

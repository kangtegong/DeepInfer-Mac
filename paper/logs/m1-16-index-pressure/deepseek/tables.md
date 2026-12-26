# DeepSeek-V4.1-Flash on the real weights, base M1: the index stage of the engine's own prefill

Printed by `tables.py` from `ix*.jsonl` in this folder (December 27). Layers 0–2 of the converted checkpoint (layer 2 is the first index layer), engine files of this PR (`8b429ad`), the repository's Markdown as the prompt, 4,096-token chunks. `m1ix.sh` ran the chains; `ds_index.py` wraps `run_flash_indexer` and the scorers from outside the engine.

| chain | run | prompt tokens | keys at the end | `DEEPINFER_DENSE_MODE` | `DEEPINFER_BLOCK_WIDE_REDUCE` | expert cache GiB | scorer launches | index calls | layer-2 index stage, s | prefill, s | experts read, GB | peak MLX GiB | swap in use | index hash | logits hash | argmax |
|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `ix188` | 1 | 188,416 | 94,208 | `auto` | unset | 9.0 | block kernel wide=0 ×240, tiled ×496 | 46 | 80.609 | 1193.2 | 722.7 | 13.15 | 274.69M | `e33d872d30673a5e` | `65d3eece459152fe` | 17928 |
| `ix188` | 2 | 188,416 | 94,208 | `auto` | 1 | 9.0 | block kernel wide=1 ×240, tiled ×496 | 46 | 72.766 | 1144.1 | 722.7 | 13.15 | 289.44M | `e33d872d30673a5e` | `65d3eece459152fe` | 17928 |
| `ix188b` | 1 | 188,416 | 94,208 | `auto` | 1 | 9.0 | block kernel wide=1 ×240, tiled ×496 | 46 | 72.379 | 1112.9 | 722.7 | 13.15 | 289.44M | `e33d872d30673a5e` | `65d3eece459152fe` | 17928 |
| `ix188b` | 2 | 188,416 | 94,208 | `auto` | unset | 9.0 | block kernel wide=0 ×240, tiled ×496 | 46 | 79.489 | 1123.3 | 722.7 | 13.15 | 289.44M | `e33d872d30673a5e` | `65d3eece459152fe` | 17928 |
| `ix65` | 1 | 65,536 | 32,768 | `block` | unset | 4.0 | block kernel wide=0 ×256 | 16 | 9.968 | 248.4 | 258.1 | 8.06 | 263.94M | `9a282059ce0f1a0c` | `520c627e8913faf3` | 22825 |
| `ix65` | 2 | 65,536 | 32,768 | `block` | 1 | 4.0 | block kernel wide=1 ×256 | 16 | 8.412 | 246.5 | 258.1 | 8.06 | 255.94M | `9a282059ce0f1a0c` | `520c627e8913faf3` | 22825 |
| `ix65` | 3 | 65,536 | 32,768 | `block` | 1 | 4.0 | block kernel wide=1 ×256 | 16 | 8.373 | 257.6 | 258.1 | 8.05 | 255.94M | `9a282059ce0f1a0c` | `520c627e8913faf3` | 22825 |
| `ix65` | 4 | 65,536 | 32,768 | `block` | unset | 4.0 | block kernel wide=0 ×256 | 16 | 10.017 | 257.4 | 258.1 | 7.87 | 257.38M | `9a282059ce0f1a0c` | `520c627e8913faf3` | 22825 |

| chain | index stage, s: as is | with `DEEPINFER_BLOCK_WIDE_REDUCE=1` | change | index hashes | logits hashes |
|---|---|---|---|---|---|
| `ix188` | 80.61 | 72.77 | -9.7% | one value | one value |
| `ix188b` | 79.49 | 72.38 | -8.9% | one value | one value |
| `ix65` | 9.97 / 10.02 | 8.41 / 8.37 | -15.6% / -16.4% | one value | one value |

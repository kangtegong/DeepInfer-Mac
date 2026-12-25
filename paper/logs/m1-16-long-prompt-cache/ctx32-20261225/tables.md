| prompt tokens | KV | prefill chunk | cache GiB | prefill peak MLX GiB | peak minus cache GiB | swap growth by first token MB | swap-outs | compressions | first token s | decode tok/s | output |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3,274 | BF16 | default | 4 | 5.49 | 1.49 | 0 | 0 | 0 | 52 | 5.13 | correct |
| 3,274 | Q8 | 2048 | 4 | 5.49 | 1.49 | 0 | 0 | 0 | 55 | 4.98 | correct |
| 8,266 | BF16 | default | 4 | 6.52 | 2.52 | 0 | 0 | 0 | 97 | 4.25 | correct |
| 8,266 | BF16 | default | 4 | 6.52 | 2.52 | 0 | 0 | 0 | 96 | 4.34 | correct |
| 8,266 | BF16 | default | 7.5 | 10.02 | 2.52 | 0 | 0 | 0 | 135 | 4.95 | correct |
| 8,266 | BF16 | default | 8.5 | 11.02 | 2.52 | 0 | 0 | 59,250 | 142 | 4.93 | correct |
| 8,266 | Q8 | 2048 | 4 | 6.45 | 2.45 | 0 | 0 | 0 | 121 | 3.76 | correct |
| 16,866 | BF16 | default | 4 | 8.30 | 4.30 | 0 | 0 | 0 | 209 | 3.59 | correct |
| 16,866 | BF16 | default | 4 | 8.30 | 4.30 | 0 | 0 | 0 | 209 | 3.48 | correct |
| 16,866 | BF16 | default | 6 | 10.30 | 4.30 | 0 | 0 | 6,431 | 241 | 3.68 | correct |
| 16,866 | BF16 | default | 6.5 | 10.80 | 4.30 | 0 | 0 | 172,782 | 250 | 3.56 | correct |
| 16,866 | Q8 | 2048 | 4 | 7.95 | 3.95 | 0 | 0 | 0 | 278 | 2.84 | correct |
| 34,786 | BF16 | default | 2 | 10.01 | 8.01 | 0 | 0 | 0 | 539 | 2.41 | correct |
| 34,786 | BF16 | default | 2.5 | 10.51 | 8.01 | 0 | 0 | 285,116 | 543 | 2.19 | correct |
| 34,786 | BF16 | default | 2.5 | 10.51 | 8.01 | 0 | 0 | 9,249 | 546 | 2.49 | correct |
| 34,786 | BF16 | default | 3 | 11.01 | 8.01 | 316 | 27,128 | 376,635 | 552 | 2.31 | correct |
| 34,786 | BF16 | default | 3 | 11.01 | 8.01 | 0 | 2,644 | 309,164 | 551 | 2.28 | correct |
| 34,786 | BF16 | default | 4 | 12.01 | 8.01 | 876 | 61,696 | 338,091 | 564 | 2.17 | correct |
| 34,786 | Q8 | 2048 | 2 | 9.28 | 7.28 | 0 | 0 | 0 | 664 | 1.85 | correct |
| 34,786 | Q8 | 2048 | 3 | 10.29 | 7.29 | 0 | 0 | 0 | 700 | 1.99 | correct |
| 34,786 | Q8 | 2048 | 3 | 10.29 | 7.29 | 0 | 0 | 0 | 698 | 1.96 | correct |
| 34,786 | Q8 | 2048 | 3.5 | 10.80 | 7.30 | 648 | 57,348 | 536,279 | 697 | 1.79 | correct |
| 34,786 | Q8 | 2048 | 3.5 | 10.80 | 7.30 | 0 | 0 | 106,475 | 695 | 1.93 | correct |
| 34,786 | Q8 | 2048 | 4 | 11.31 | 7.31 | 622 | 82,820 | 1,172,367 | 728 | 1.94 | correct |

BF16: peak minus cache = 0.81 + 0.207 GiB per 1K prompt tokens (4 prompt lengths, worst fit error 0.00 GiB)
Q8 chunk 2048: peak minus cache = 0.90 + 0.184 GiB per 1K prompt tokens (4 prompt lengths, worst fit error 0.04 GiB)

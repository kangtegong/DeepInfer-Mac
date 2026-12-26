# The cost of one rounding on the GPU

Printed by `tables.py` from the `cast-*.jsonl` files in this folder (December 27; `tools/cast_bench.py --n 1048576 --k 1024`, two runs per Mac, nine timed repeats each, medians). The kernel adds 1,024 products per input value; ps = picoseconds per product. The three rounded variants add their cost to the multiply-add in the first column.

| GPU | run | multiply-add alone, ms | ps per product | + `static_cast<bfloat>`, ps | + the same rounding in three integer operations, ps | + `static_cast<half>`, ps | bfloat / half | bfloat / integer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Apple M1 | 1 | 6.292 | 5.86 | 7.50 | 4.24 | 0.47 | 16.1 | 1.77 |
| Apple M1 | 2 | 6.374 | 5.94 | 7.42 | 4.18 | 0.42 | 17.8 | 1.78 |
| Apple M4 | 1 | 3.406 | 3.17 | 0.17 | 1.94 | 0.13 | 1.3 | 0.09 |
| Apple M4 | 2 | 3.414 | 3.18 | 0.14 | 1.89 | 0.15 | 0.9 | 0.07 |

| variant | output hash, by GPU and run |
|---|---|
| none | Apple M1 1: `79f0668006f6`, Apple M1 2: `79f0668006f6`, Apple M4 1: `79f0668006f6`, Apple M4 2: `79f0668006f6` |
| bfloat | Apple M1 1: `4b91f22a06e8`, Apple M1 2: `4b91f22a06e8`, Apple M4 1: `4b91f22a06e8`, Apple M4 2: `4b91f22a06e8` |
| int | Apple M1 1: `4b91f22a06e8`, Apple M1 2: `4b91f22a06e8`, Apple M4 1: `4b91f22a06e8`, Apple M4 2: `4b91f22a06e8` |
| half | Apple M1 1: `b9845a6fd2e7`, Apple M1 2: `b9845a6fd2e7`, Apple M4 1: `b9845a6fd2e7`, Apple M4 2: `b9845a6fd2e7` |

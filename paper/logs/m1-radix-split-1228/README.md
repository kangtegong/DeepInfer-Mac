# Packed Top-512 selector on a base M1

Raw data for `DEEPINFER_M1_RADIX_SPLIT=1`. `python paper/logs/m1-radix-split-1228/summary.py` recomputes every number below.

MacBook Pro M1 (13-inch, 8 GPU cores, 16 GiB), macOS 15.6.1, Python 3.12.8, MLX 0.33.0, AC power, measured on Dec 28. Inputs are the published Layer 2 captures in `paper/logs/night18/captures`. No model weights are loaded. macOS photo analysis and Spotlight were using the CPU during all four runs. The GPU was idle before them, and the arms alternate within each shape.

## Files

- `run-1.jsonl`, `run-2.jsonl`: the repository driver, stock against split. 19 shapes, 4 warmups, then 20 pairs. Two fresh processes, the second with the row order reversed.
- `scan4-1.jsonl`, `scan4-2.jsonl`: `scan4_ab.py`, which adds `DEEPINFER_RADIX_SCAN4=1` as a third arm and 32 rows. 22 shapes, 6 warmups, then 24 rounds through all six arm orders. The second process visits the shapes in reverse.
- `summary.py`: the tables.

## Results

Median time saved against stock.

| Runs | Arm | Selector, run 1 | Selector, run 2 | Full indexer, run 1 | Full indexer, run 2 |
|---|---|---:|---:|---:|---:|
| repository driver, 19 shapes | split | 35.9% | 36.6% | 4.1% | 3.9% |
| three arms, same 19 shapes | split | 35.4% | 37.5% | 3.6% | 3.4% |
| three arms, same 19 shapes | SCAN4 | 8.2% | 7.1% | 1.1% | 1.2% |

Split is faster in both runs on 19 of 19 shapes for the selector. For the complete indexer it is 18 of 19 with the repository driver, where 4 × 262,272 did not change (+0.2% / -0.1%), and 19 of 19 with three arms. SCAN4 is faster in both runs on 12 of 19 shapes for the complete indexer.

Every timed output equals the captured IDs.

## Commands

```sh
export PYTHONPATH=.:scripts:experiments
python experiments/m4_radix_split_ab.py --rows 1 2 4 8 9 16 --pairs 20 > run-1.jsonl
python experiments/m4_radix_split_ab.py --rows 16 9 8 4 2 1 --pairs 20 > run-2.jsonl
python paper/logs/m1-radix-split-1228/scan4_ab.py --rounds 24 > scan4-1.jsonl
python paper/logs/m1-radix-split-1228/scan4_ab.py --rounds 24 --reverse > scan4-2.jsonl
```

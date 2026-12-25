# Results

All times were measured on one NVIDIA RTX 4090 under Windows. They say nothing about another card or operating system.

## Time of one call

`scripts/time_kernels.py` ran on December 24, 2026 by the protocol of [model.md](model.md#timing-the-kernels). The record is [kernels-20261224.json](../results/kernels-20261224.json), and its predictions come from the [calibration record](../results/bandwidth-20261224.json), which was committed first. The card was at 1 percent load before the run.

Each cell holds the median time of a call in microseconds and, in brackets, its ratio to the prediction. A ratio more than 25 percent away from 1 is a miss. By the rule of [model.md](model.md#explaining-a-miss), `c` marks a miss that the cost of a call explains and `n` a miss that is not explained. The smallest call is the median time of a call on 8 rows and 128 columns.

| Path | Rows by columns | Smallest call | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|---|
| `int4 CUDA` | 2048 by 2048 | 11.3 | 13.5 (1.06) | 13.8 (1.08) | 15.2 (1.19) | 18.9 (1.48 n) | 26.0 (2.02 n) |
| `int4 CUDA` | 8192 by 2048 | 11.3 | 19.5 (0.95) | 19.6 (0.95) | 25.0 (1.21) | 36.6 (1.76 n) | 62.6 (2.99 n) |
| `int4 CUDA` | 2048 by 8192 | 11.3 | 19.4 (0.94) | 19.9 (0.97) | 23.4 (1.13) | 35.6 (1.72 n) | 59.6 (2.85 n) |
| `int4 Triton` | 2048 by 2048 | 164.3 | 115.0 (9.04 n) | 94.1 (7.39 n) | 100.7 (7.90 n) | 118.8 (9.29 n) | 118.4 (9.20 n) |
| `int4 Triton` | 8192 by 2048 | 164.3 | 267.4 (12.99 n) | 194.3 (9.43 c) | 216.1 (10.46 c) | 290.3 (13.99 n) | 279.4 (13.34 n) |
| `int4 Triton` | 2048 by 8192 | 164.3 | 274.1 (13.32 n) | 188.1 (9.13 c) | 213.8 (10.35 c) | 284.6 (13.72 n) | 278.3 (13.29 n) |
| `int4 torch` | 2048 by 2048 | 10.7 | 12.7 (1.00) | 12.7 (1.00) | 12.9 (1.01) | 14.3 (1.12) | 17.3 (1.34 n) |
| `int4 torch` | 8192 by 2048 | 10.7 | 19.2 (0.93) | 19.0 (0.92) | 19.1 (0.92) | 19.6 (0.94) | 34.2 (1.63 n) |
| `int4 torch` | 2048 by 8192 | 10.7 | 19.2 (0.93) | 20.0 (0.97) | 20.6 (1.00) | 22.4 (1.08) | 45.5 (2.17 n) |
| `int8 CUDA` | 2048 by 2048 | 11.2 | 14.8 (0.98) | 14.7 (0.98) | 14.6 (0.97) | 15.8 (1.05) | 20.5 (1.35 n) |
| `int8 CUDA` | 8192 by 2048 | 11.2 | 27.7 (0.93) | 27.6 (0.92) | 28.1 (0.94) | 30.0 (1.00) | 40.7 (1.35 n) |
| `int8 CUDA` | 2048 by 8192 | 11.2 | 28.5 (0.96) | 27.9 (0.94) | 27.8 (0.93) | 30.3 (1.01) | 43.2 (1.43 n) |
| `int8 Triton` | 2048 by 2048 | 62.1 | 139.6 (9.28 n) | 89.0 (5.92 n) | 95.0 (6.31 n) | 114.9 (7.61 n) | 111.1 (7.32 n) |
| `int8 Triton` | 8192 by 2048 | 62.1 | 266.1 (8.92 n) | 181.2 (6.07 n) | 205.0 (6.86 n) | 277.2 (9.24 n) | 269.1 (8.91 n) |
| `int8 Triton` | 2048 by 8192 | 62.1 | 263.9 (8.85 n) | 179.6 (6.02 n) | 211.7 (7.08 n) | 279.2 (9.31 n) | 270.8 (8.97 n) |
| `bf16 matmul` | 2048 by 2048 | 16.1 | 24.1 (1.21) | 28.0 (1.40 c) | 27.5 (1.38 c) | 28.0 (1.40 c) | 27.8 (1.38 c) |
| `bf16 matmul` | 8192 by 2048 | 16.1 | 49.7 (1.00) | 51.3 (1.04) | 51.0 (1.03) | 50.6 (1.02) | 51.3 (1.03) |
| `bf16 matmul` | 2048 by 8192 | 16.1 | 50.8 (1.03) | 60.8 (1.23) | 60.7 (1.23) | 61.0 (1.23) | 60.8 (1.22) |

Of the 90 timings, 44 lie within 25 percent of the prediction, 8 are misses explained by the cost of a call and 38 are misses that are not explained. Four of the 8 belong to `int4 Triton` and rest on a smallest call that had not settled.

The CUDA kernels lie within 21 percent of the prediction up to batch 4, and `int8 CUDA` within 8 percent up to batch 8. `int4 CUDA` takes 1.5 to 1.8 times as long as predicted at batch 8 and 2.0 to 3.0 times at batch 16, and `int8 CUDA` takes 1.35 to 1.43 times as long at batch 16. The model leaves out arithmetic and [says](model.md#bytes-moved) that it may predict too short a time at large batches. No measurement here shows that arithmetic is the reason, so these misses count as not explained.

The 4 bit kernel of PyTorch, `int4 torch`, takes up to 6 percent less time than `int4 CUDA` at batch 1 and 12 to 46 percent less from batch 4 on. At 8192 by 2048 and batch 16 it takes 34.2 microseconds, against 62.6.

The Triton kernels take 6 to 14 times as long as predicted and are slower than `torch.matmul` in 16 bits in every case. The reason is not known.

The four misses of `int4 Triton` that the rule marks with `c` should not be read as explained. The time of the smallest call of that path fell while it was being measured. Its first 36 samples took 136 to 188 microseconds and its last 14 took 71 to 101. The median of 164.3 therefore describes the earlier samples only. The rule would need a cost of a call of at least 139.9 microseconds to explain any of the four. With the median of the last 14 samples, 75.0, it explains none of them and one other miss of the path, 2048 by 2048 at batch 2. On each of the other five paths the median of the last 14 samples lies within 0.2 microseconds of the median of all 50. The cause of the fall was not recorded.

At batch 1 and 8192 by 2048, `int4 CUDA` takes 19.5 microseconds and `int8 CUDA` 27.7, against 49.7 for `torch.matmul` in 16 bits. That order changes with the batch. From batch 8 on `int4 CUDA` takes 17 to 54 percent longer than `int8 CUDA` on every shape. At batch 16 and 8192 by 2048 its 62.6 microseconds are also longer than the 51.3 of `torch.matmul`. `int8 CUDA` takes 21 to 54 percent less time than `torch.matmul` in every case.

The 4 bit weights raise the [perplexity](perplexity.md#result) of the model by 24.5 percent and the 8 bit weights by 0.2 percent.

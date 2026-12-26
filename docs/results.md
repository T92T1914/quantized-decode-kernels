# Results

All times were measured on one NVIDIA RTX 4090 under Windows. They say nothing about another card or operating system.

<picture>
<source media="(max-width: 700px)" srcset="figures/times-narrow.svg">
<img src="figures/times-wide.svg" alt="Measured time over predicted time for six paths. The perplexity, the quality cost, is 10.708, 10.710 and 10.706 for int4 CUDA, int4 Triton and int4 torch, 9.126 and 9.127 for int8 CUDA and int8 Triton, and 9.106 in 16 bits. Kernel calls of the CUDA, torch and 16 bit paths take 0.9 to 3 times their prediction, those of the Triton kernels 5.9 to 14 times, and every decode step more than twice.">
</picture>

The figure shows the median of every kernel call and decode step below, divided by its prediction, beside the [perplexity](perplexity.md#result) of each path. `scripts/draw_figure.py` draws it from the records with matplotlib and the static faces of Inter 4.001, and [its receipt](figures/times.json) holds the hashes of what went into it:

```
pip install -e ".[figure]"
python scripts/draw_figure.py --fonts <folder of the Inter faces>
```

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

The 4 bit weights raise the [perplexity](perplexity.md#result) of the model by 17.6 percent and the 8 bit weights by 0.2 percent. The scores are from December 25, after the [offset of the 4 bit format](choices.md#the-offset) had changed. The timed calls and decode steps read weights with the earlier offset, in the same number of bytes and through the same code.

## Time of one decode step

`scripts/time_decode.py` ran the model directly after the kernels by the protocol of [model.md](model.md#timing-a-decode-step). The record is [decode-20261224.json](../results/decode-20261224.json). The card was at 0 percent load before the run.

Tokens per second, over all rows of the batch:

| Path | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|
| `int4 CUDA` | 125 | 244 | 496 | 988 | 2,056 |
| `int4 Triton` | 44 | 107 | 214 | 322 | 666 |
| `int4 torch` | 132 | 252 | 515 | 1,013 | 2,165 |
| `int8 CUDA` | 123 | 252 | 503 | 943 | 1,995 |
| `int8 Triton` | 43 | 115 | 222 | 324 | 665 |
| `bf16 matmul` | 106 | 211 | 406 | 835 | 1,680 |

The 8 bit weights raise the [perplexity](perplexity.md#result) from 9.106 to 9.126 and the 4 bit weights raise it to 10.708 with `int4 CUDA`. With `int8 CUDA` the model decodes 13 to 24 percent more tokens per second than in 16 bits, and with `int4 CUDA` 16 to 22 percent more. `int4 CUDA` decodes between 3 percent fewer and 5 percent more tokens per second than `int8 CUDA`, so in this decoder the smaller weights of that kernel cost quality and bring little speed. `int4 torch` decodes 3 to 6 percent more than `int4 CUDA` at every batch size. The Triton kernels decode fewer tokens per second than 16 bits at every batch size.

The median step in milliseconds, with its ratio to the prediction. `l` marks a miss explained by launches and `n` a miss that is not explained:

| Path | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|
| `int4 CUDA` | 8.01 (6.21 l) | 8.19 (6.15 l) | 8.06 (5.71 l) | 8.10 (5.15 l) | 7.78 (4.11 l) |
| `int4 Triton` | 22.84 (17.70 n) | 18.75 (14.09 l) | 18.68 (13.23 l) | 24.88 (15.82 n) | 24.04 (12.69 n) |
| `int4 torch` | 7.58 (5.88 l) | 7.94 (5.97 l) | 7.77 (5.50 l) | 7.90 (5.02 l) | 7.39 (3.90 l) |
| `int8 CUDA` | 8.12 (3.73 l) | 7.94 (3.58 l) | 7.95 (3.46 l) | 8.48 (3.45 l) | 8.02 (2.88 l) |
| `int8 Triton` | 23.30 (10.70 n) | 17.38 (7.84 l) | 18.00 (7.83 l) | 24.66 (10.03 n) | 24.07 (8.65 n) |
| `bf16 matmul` | 9.45 (2.32 l) | 9.47 (2.31 l) | 9.85 (2.35 l) | 9.58 (2.20 l) | 9.52 (2.04 l) |

All 30 steps are misses, 24 explained by launches and 6 not explained. The predictions lie between 1.3 and 4.7 ms. Launching the calls of a step takes longer than that on every path:

| Path | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|
| `int4 CUDA` | 7.81 | 7.98 | 7.85 | 7.89 | 7.06 |
| `int4 Triton` | 17.58 | 18.39 | 18.06 | 17.48 | 17.51 |
| `int4 torch` | 7.38 | 7.68 | 7.56 | 7.67 | 7.17 |
| `int8 CUDA` | 7.90 | 7.74 | 7.75 | 8.27 | 7.80 |
| `int8 Triton` | 15.91 | 17.04 | 16.57 | 16.36 | 16.03 |
| `bf16 matmul` | 9.24 | 9.24 | 9.62 | 9.35 | 9.27 |

The decoder launches 580 calls from Python for each step. That takes 7 to 10 ms for the CUDA, `torch` and 16 bit paths, and the card finishes 0.2 to 0.7 ms after the last launch. The bytes of the weights therefore have little part in the time of these steps.

For the Triton paths the launches take 16 to 18 ms. The card finishes 0.3 to 1.4 ms after them at batch 2 and 4, where the rule marks the steps with `l`, and 5 to 8 ms after them at the other batch sizes. The mark is weak evidence here. The same calls timed one by one add up to 20 to 24 ms without the launch floor, longer than these steps, so the card may have been busy throughout.

The time saved against 16 bits in milliseconds, with its ratio to the prediction:

| Path | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|
| `int4 CUDA` | 1.44 (0.52 l) | 1.28 (0.46 l) | 1.79 (0.64 l) | 1.48 (0.53 l) | 1.74 (0.63 l) |
| `int4 Triton` | -13.39 (-4.82 n) | -9.28 (-3.34 l) | -8.82 (-3.18 l) | -15.31 (-5.51 n) | -14.51 (-5.23 n) |
| `int4 torch` | 1.87 (0.67 l) | 1.53 (0.55 l) | 2.09 (0.75) | 1.67 (0.60 l) | 2.13 (0.77) |
| `int8 CUDA` | 1.34 (0.71 l) | 1.53 (0.81) | 1.90 (1.01) | 1.10 (0.58 l) | 1.50 (0.79) |
| `int8 Triton` | -13.85 (-7.33 n) | -7.91 (-4.19 l) | -8.15 (-4.32 l) | -15.09 (-7.99 n) | -14.55 (-7.70 n) |

Of the 25 savings, 5 lie within 25 percent of the prediction, 14 are misses explained by launches and 6 are misses that are not explained. All 6 belong to the Triton paths, which take longer than 16 bits and save nothing.

The 5 savings near the prediction are no evidence for the bandwidth model. The 16 bit path takes 1.1 to 2.2 ms longer to launch than the CUDA and `torch` paths, and that difference is about as large as the whole saving. Why the launches differ was not measured.

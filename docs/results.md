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

Of the 90 timings, 44 lie within 25 percent of the prediction, 8 are misses explained by the cost of a call and 38 are misses that are not explained. Four of the 8 belong to `int4 Triton` and rest on a smallest call that had not settled. A later run gives a reason for 26 of the 38 and for these four. It is described below under The parts of a call. A run after that gives one for 10 of the other 12 and is described under Calls with cached weights.

The CUDA kernels lie within 21 percent of the prediction up to batch 4, and `int8 CUDA` within 8 percent up to batch 8. `int4 CUDA` takes 1.5 to 1.8 times as long as predicted at batch 8 and 2.0 to 3.0 times at batch 16, and `int8 CUDA` takes 1.35 to 1.43 times as long at batch 16. The bandwidth model leaves out arithmetic and [says](model.md#bytes-moved) that it may predict too short a time at large batches. These timings do not show whether arithmetic is the reason, so the misses count as not explained in this table. The calls with cached weights below show that all but one of them are work on the card or the cost of a call.

The 4 bit kernel of PyTorch, `int4 torch`, takes up to 6 percent less time than `int4 CUDA` at batch 1 and 12 to 46 percent less from batch 4 on. At 8192 by 2048 and batch 16 it takes 34.2 microseconds, against 62.6.

The Triton kernels take 6 to 14 times as long as predicted and are slower than `torch.matmul` in 16 bits in every case. The parts of a call below show where the time goes.

The four misses of `int4 Triton` that the rule marks with `c` should not be read as explained. The time of the smallest call of that path fell while it was being measured. Its first 36 samples took 136 to 188 microseconds and its last 14 took 71 to 101. The median of 164.3 therefore describes the earlier samples only. The rule would need a cost of a call of at least 139.9 microseconds to explain any of the four. With the median of the last 14 samples, 75.0, it explains none of them and one other miss of the path, 2048 by 2048 at batch 2. On each of the other five paths the median of the last 14 samples lies within 0.2 microseconds of the median of all 50. The cause of the fall was not recorded. The later run began with a smaller fall, from 93.3 to 71.5 microseconds.

At batch 1 and 8192 by 2048, `int4 CUDA` takes 19.5 microseconds and `int8 CUDA` 27.7, against 49.7 for `torch.matmul` in 16 bits. That order changes with the batch. From batch 8 on `int4 CUDA` takes 17 to 54 percent longer than `int8 CUDA` on every shape. At batch 16 and 8192 by 2048 its 62.6 microseconds are also longer than the 51.3 of `torch.matmul`. `int8 CUDA` takes 21 to 54 percent less time than `torch.matmul` in every case.

The 4 bit weights raise the [perplexity](perplexity.md#result) of the model by 17.6 percent and the 8 bit weights by 0.2 percent. The scores are from December 25, after the [offset of the 4 bit format](choices.md#the-offset) had changed. The timed calls and decode steps read weights with the earlier offset, in the same number of bytes and through the same code.

## The parts of a call

[`scripts/time_parts.py`](../scripts/time_parts.py) took the calls apart on December 26, 2026 by the protocol of [model.md](model.md#splitting-a-miss), with the kernels of version 0.1.0. The record is [parts-20261226.json](../results/parts-20261226.json). The card was at 12 percent load before the run, at a clock of 420 MHz. The smallest call of every path settled. The reasons in this section come from that run, which is later than the timings they explain.

The table divides each timing of December 24 by the time that its parts add up to. That time is the cost of a call and the longer of two others, the work on the card with cached weights and the reading of the bytes at the measured bandwidth. The misses of the table above are marked again, with `w` for a miss explained by work on the card, `c` for one explained by the cost of a call and `n` for one that is not explained.

| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| `int4 CUDA` | 2048 by 2048 | 0.98 | 1.00 | 1.10 | 1.36 n | 1.86 n |
| `int4 CUDA` | 8192 by 2048 | 0.90 | 0.90 | 1.15 | 1.67 n | 1.57 n |
| `int4 CUDA` | 2048 by 8192 | 0.89 | 0.92 | 1.07 | 1.63 n | 1.61 n |
| `int4 Triton` | 2048 by 2048 | 1.01 w | 1.01 w | 1.01 w | 1.00 w | 1.01 w |
| `int4 Triton` | 8192 by 2048 | 0.99 w | 1.05 w | 0.98 w | 1.00 w | 1.01 w |
| `int4 Triton` | 2048 by 8192 | 0.97 w | 1.00 w | 1.00 w | 1.00 w | 1.00 w |
| `int4 torch` | 2048 by 2048 | 0.92 | 0.92 | 0.93 | 1.03 | 1.24 c |
| `int4 torch` | 8192 by 2048 | 0.89 | 0.88 | 0.88 | 0.90 | 1.56 n |
| `int4 torch` | 2048 by 8192 | 0.89 | 0.92 | 0.95 | 1.03 | 2.07 n |
| `int8 CUDA` | 2048 by 2048 | 0.91 | 0.90 | 0.90 | 0.97 | 1.25 n |
| `int8 CUDA` | 8192 by 2048 | 0.89 | 0.89 | 0.90 | 0.96 | 1.29 n |
| `int8 CUDA` | 2048 by 8192 | 0.92 | 0.90 | 0.90 | 0.97 | 1.38 n |
| `int8 Triton` | 2048 by 2048 | 1.32 n | 1.04 w | 1.03 w | 1.05 w | 1.03 w |
| `int8 Triton` | 8192 by 2048 | 1.00 w | 1.02 w | 1.02 w | 1.02 w | 0.97 w |
| `int8 Triton` | 2048 by 8192 | 0.99 w | 1.01 w | 1.04 w | 1.01 w | 1.01 w |
| `bf16 matmul` | 2048 by 2048 | 0.92 | 1.07 c | 1.05 c | 1.07 c | 1.06 c |
| `bf16 matmul` | 8192 by 2048 | 0.89 | 0.92 | 0.91 | 0.91 | 0.92 |
| `bf16 matmul` | 2048 by 8192 | 0.91 | 1.09 | 1.09 | 1.09 | 1.09 |

Of the 46 misses, 29 are explained by work on the card, 5 by the cost of a call and 12 are not explained. All 29 belong to the Triton kernels. The four of `int4 Triton` that had rested on an unsettled call are among them.

Three marks are narrow. `int4 torch` on 2048 by 2048 at batch 16 has a ratio of 1.24, just inside the limit of 1.25, and moved from `n` to `c` because its smallest call took 11.2 microseconds here and 10.7 on December 24. `int8 CUDA` on the same shape and batch has 1.2515, just outside the limit, and keeps `n`. `int4 Triton` on 2048 by 2048 at batch 2 would have the mark `c` if its smallest call took 2 percent longer.

A call of a Triton kernel spends its time on two things that the prediction leaves out, and the bandwidth of device memory does not limit it. The first is the cost of a call. The smallest call takes 71.3 microseconds with `int4 Triton` and 63.5 with `int8 Triton`, and 64.7 and 57.0 of them pass before the launch returns to Python. On the other paths the smallest call takes 11.2 to 16.3 microseconds. The second is the work on the card. It takes 22 to 219 microseconds, while reading the bytes of the same calls would take 2.6 to 20.1. The work takes 0.94 to 1.03 times as long with weights in device memory as with cached weights. The cost of a call and the work together come within 6 percent of 29 of the 30 Triton timings. On 2048 by 2048 the cost of a call is 58 to 76 percent of that sum, so the mark `w` says less about the work there.

The run does not show why the launch of a Triton kernel takes that long. What the card does during its work is not settled either. The counted reads below fit it, but they were found from the timings of December 24.

Microseconds of work on the card with cached weights, with its ratio to the time of the [counted reads](model.md#reads-inside-a-multiprocessor):

| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| `int4 CUDA` | 2048 by 2048 | 1.2 (1.61) | -2.3 (-1.63) | -4.8 (-1.67) | -15.7 (-2.75) | -9.3 (-0.81) |
| `int4 CUDA` | 8192 by 2048 | -17.1 (-5.99) | -15.4 (-2.69) | -9.2 (-0.80) | 3.1 (0.14) | 28.6 (0.63) |
| `int4 CUDA` | 2048 by 8192 | -13.0 (-4.54) | -14.7 (-2.58) | -9.3 (-0.81) | 1.9 (0.08) | 25.9 (0.57) |
| `int4 Triton` | 2048 by 2048 | 43.0 (0.84) | 22.1 (0.65) | 28.9 (0.84) | 47.1 (0.91) | 45.8 (0.89) |
| `int4 Triton` | 8192 by 2048 | 200.0 (0.97) | 114.4 (0.83) | 148.7 (1.08) | 217.7 (1.06) | 204.4 (0.99) |
| `int4 Triton` | 2048 by 8192 | 209.9 (1.02) | 116.0 (0.84) | 142.5 (1.04) | 213.5 (1.04) | 206.6 (1.00) |
| `int4 torch` | 2048 by 2048 | -8.5 | -0.2 | -3.0 | -0.7 | -17.6 |
| `int4 torch` | 8192 by 2048 | -18.7 | -19.4 | -18.8 | -15.6 | -5.0 |
| `int4 torch` | 2048 by 8192 | -18.9 | -17.4 | -15.5 | -10.9 | 9.2 |
| `int8 CUDA` | 2048 by 2048 | -1.0 (-2.74) | -7.7 (-10.71) | -7.4 (-5.20) | -15.8 (-5.51) | -4.6 (-0.81) |
| `int8 CUDA` | 8192 by 2048 | -18.9 (-13.24) | -18.6 (-6.49) | -16.1 (-2.82) | -9.0 (-0.79) | 4.6 (0.20) |
| `int8 CUDA` | 2048 by 8192 | -18.5 (-12.91) | -16.9 (-5.92) | -12.7 (-2.23) | -7.1 (-0.62) | 5.4 (0.24) |
| `int8 Triton` | 2048 by 2048 | 42.2 (0.82) | 21.8 (0.63) | 28.4 (0.83) | 45.9 (0.89) | 44.3 (0.86) |
| `int8 Triton` | 8192 by 2048 | 201.6 (0.98) | 113.6 (0.83) | 137.4 (1.00) | 209.5 (1.02) | 214.4 (1.04) |
| `int8 Triton` | 2048 by 8192 | 202.2 (0.98) | 113.9 (0.83) | 140.1 (1.02) | 211.6 (1.03) | 203.3 (0.99) |
| `bf16 matmul` | 2048 by 2048 | -24.2 | -23.2 | -23.0 | -22.6 | -21.9 |
| `bf16 matmul` | 8192 by 2048 | 4.8 | -20.0 | -20.1 | -18.9 | -17.6 |
| `bf16 matmul` | 2048 by 8192 | 5.6 | -1.7 | -1.9 | -1.3 | -0.1 |

For 28 of the 30 Triton cases the work lies within 25 percent of the counted reads, which are the loads of `tl.dot` from shared memory. The other two are the calls on 2048 by 2048 at batch 2, with ratios of 0.65 and 0.63. The count was found from the times of December 24, so the agreement was expected and does not test it. The count is the same at batch 2 and 4, while the work at batch 2 is 17 to 23 percent shorter on every shape. None of the 30 CUDA cases lies within 25 percent of the count, because their work could not be measured. The run was meant to test the count on these kernels and did not.

The timing of `int8 Triton` on 2048 by 2048 at batch 1 stays unexplained. Its samples of December 24 lie between 109 and 242 microseconds with a median of 139.6. The same call took 113.9 microseconds on December 26.

The smallest call of `int4 Triton` fell from 93.3 to 71.5 microseconds within its first three windows of 200 calls, and the median of no later window was above 85. That of `int8 Triton` had 9 of 318 windows above 85, the highest at 122.

The work of the CUDA, `torch` and 16 bit paths cannot be read from this run. It is the time between two events around 20 calls, divided by 20, less that of the smallest call. With cached weights it is negative in 50 of the 60 cases, and with weights in device memory in 37. Many samples contain extra time that the shortest samples of the same case do not. Of all 3,720 samples, 1,110 took over 100 microseconds longer than the shortest sample of their case, and the largest difference was 1,600. On the three layer shapes the median of the differences over 100 microseconds is 359 for the Triton paths and 358 for the others. By the protocol, a pause between two portions of launches counts as work. The differences fit such pauses and would also fit other work on the card, and the record does not show their cause.

The smallest calls suffer most. On the CUDA, `torch` and 16 bit paths 56 of their 80 samples contain such a difference, and the median that is subtracted lies 19 to 27 microseconds above the shortest sample. On the Triton paths it is 14 of 40 samples and at most 3.0 microseconds. With the shortest sample of each case in place of the median the work of the Triton calls changes by at most 14 percent, and their marks stay the same.

The 11 misses of `int4 CUDA`, `int8 CUDA` and `int4 torch` marked with `n` therefore have no reason in this record. With the shortest samples 9 of them would be explained by work on the card. That choice was made after the samples had been read, so it gives no mark here. The calls with cached weights below give a reason for 10 of them.

The whole call on 2048 by 2048 at batch 1 checks the parts. All times are in microseconds, and the brackets hold the sum of the cost of a call and the work, divided by the whole call:

| Path | Weights in | Launch | Work on the card | Whole call | Sum of the parts |
|---|---|---|---|---|---|
| `int4 CUDA` | device memory | 10.1 | 2.3 | 14.5 | 13.5 (0.93) |
| `int4 CUDA` | cache | 8.2 | 1.2 | 12.8 | 12.4 (0.97) |
| `int4 Triton` | device memory | 67.6 | 44.2 | 117.9 | 115.5 (0.98) |
| `int4 Triton` | cache | 65.2 | 43.0 | 114.8 | 114.3 (1.00) |
| `int4 torch` | device memory | 8.3 | -2.1 | 13.4 | 9.1 (0.68) |
| `int4 torch` | cache | 8.0 | -8.5 | 12.9 | 2.7 (0.21) |
| `int8 CUDA` | device memory | 8.2 | 1.5 | 15.0 | 12.8 (0.85) |
| `int8 CUDA` | cache | 8.4 | -1.0 | 13.3 | 10.3 (0.78) |
| `int8 Triton` | device memory | 64.7 | 43.4 | 113.9 | 106.9 (0.94) |
| `int8 Triton` | cache | 57.5 | 42.2 | 106.2 | 105.7 (1.00) |
| `bf16 matmul` | device memory | 12.4 | -16.0 | 23.5 | 0.3 (0.01) |
| `bf16 matmul` | cache | 12.8 | -24.2 | 19.5 | -7.9 (-0.40) |

On the Triton paths the sum lies within 7 percent of the whole call. The sum of `int4 CUDA` does too, although its work cannot be read. On the other three paths it is 15 to 140 percent too small.

## Calls with cached weights

[`scripts/time_cached.py`](../scripts/time_cached.py) timed the calls again on December 26, 2026 by the protocol of [model.md](model.md#calls-with-cached-weights), with weights in device memory and with one copy of the weights that stays in the L2 cache. The 11 calls of `int4 CUDA`, `int8 CUDA` and `int4 torch` without a reason took 0.89 to 1.09 times as long with weights in device memory as with cached weights. The bandwidth of device memory therefore does not explain their misses.

The record is [cached-20261226.json](../results/cached-20261226.json). The card was at 11 percent load before the run, at a clock of 420 MHz, and 3,620 MiB of its memory were in use. The record does not list the programs that held it. The smallest call of every path settled. The reasons in this section come from that run, which is later than the timings they explain.

The run measures the work of a call in two ways. One is the whole call less the smallest call of the path. The other is the time that the profiler of PyTorch reports for the kernels alone, again less that of the smallest call. A miss has a reason only if both ways give the same one. The table divides each timing of December 24 by a sum. It adds the cost of a call to the longer of two other times, the work of the kernels alone with cached weights and the reading of the bytes. The marks are `w`, `c` and `n` as above.

| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| `int4 CUDA` | 2048 by 2048 | 0.95 | 0.92 | 0.86 | 0.82 w | 0.75 n |
| `int4 CUDA` | 8192 by 2048 | 0.88 | 0.88 | 1.00 | 0.98 w | 0.99 w |
| `int4 CUDA` | 2048 by 8192 | 0.87 | 0.90 | 0.93 | 0.99 w | 0.99 w |
| `int4 Triton` | 2048 by 2048 | 0.94 w | 0.93 w | 0.94 w | 0.94 w | 0.95 w |
| `int4 Triton` | 8192 by 2048 | 0.98 w | 1.01 w | 1.00 w | 1.00 w | 0.99 w |
| `int4 Triton` | 2048 by 8192 | 0.99 w | 0.97 w | 0.97 w | 0.97 w | 0.98 w |
| `int4 torch` | 2048 by 2048 | 0.86 | 0.86 | 0.86 | 0.82 | 0.84 c |
| `int4 torch` | 8192 by 2048 | 0.88 | 0.87 | 0.87 | 0.89 | 1.00 w |
| `int4 torch` | 2048 by 8192 | 0.88 | 0.91 | 0.94 | 0.90 | 0.93 w |
| `int8 CUDA` | 2048 by 2048 | 0.91 | 0.90 | 0.89 | 0.83 | 0.84 c |
| `int8 CUDA` | 8192 by 2048 | 0.89 | 0.89 | 0.90 | 0.96 | 1.01 w |
| `int8 CUDA` | 2048 by 8192 | 0.92 | 0.90 | 0.89 | 0.97 | 1.07 w |
| `int8 Triton` | 2048 by 2048 | 1.24 n | 0.97 w | 0.97 w | 0.99 w | 0.97 w |
| `int8 Triton` | 8192 by 2048 | 1.01 w | 0.99 w | 0.99 w | 0.99 w | 0.99 w |
| `int8 Triton` | 2048 by 8192 | 0.99 w | 0.98 w | 1.01 w | 0.99 w | 0.99 w |
| `bf16 matmul` | 2048 by 2048 | 0.91 | 1.06 c | 1.04 c | 1.02 c | 0.99 c |
| `bf16 matmul` | 8192 by 2048 | 0.89 | 0.92 | 0.91 | 0.90 | 0.91 |
| `bf16 matmul` | 2048 by 8192 | 0.91 | 1.09 | 1.08 | 1.09 | 1.08 |

Of the 46 misses, 38 are explained by work on the card, 6 by the cost of a call and 2 are not explained. The marks of 10 misses changed, all from `n`. Nine of them have the mark `w` now. These are `int4 CUDA` at batch 8 on all three shapes, and `int4 CUDA`, `int4 torch` and `int8 CUDA` at batch 16 on the two larger shapes. The tenth is `int8 CUDA` on 2048 by 2048 at batch 16, with the mark `c`. This mark is narrow. The timing is 1.244 times the cost of a call and the reading of the bytes together, just inside the limit of 1.25. The smallest call took 11.4 microseconds here and 11.3 in the run before, and with 11.3 the mark would be `w`.

The two ways disagree on the two misses that are left. `int4 CUDA` on 2048 by 2048 at batch 16 has a ratio of 0.748 with the kernels alone, just outside the limit of 0.75, and 1.02 with the whole calls. The kernel took 23.5 microseconds in the first 900 profiled calls and 24.4 in the last 100, which hold the samples that count. With 23.5 the ratio would be 0.77 and the mark `w`. `int8 Triton` on 2048 by 2048 at batch 1 has 1.24 with the kernels alone and 1.29 with the whole calls. That call took 139.6 microseconds on December 24 and 111.6 in this run.

In 24 of the 90 cases the work from the whole calls lies more than 25 percent away from that of the kernels alone. These are all 20 calls on 2048 by 2048 of the four paths without Triton, `int4 torch` on 8192 by 2048 at batch 1 and 2, and `int4 CUDA` and `int4 torch` on 2048 by 8192 at batch 1. The kernels alone gave the longer work in 23 of them, all but `int8 CUDA` on 2048 by 2048 at batch 1. A lower clock under the profiler would lengthen the work in the other 19 on 2048 by 2048, but the clocks on record do not account for all of it. After those profiled calls the card showed 1,620 to 2,115 MHz, and after the whole calls on the same shape 2,505 to 2,865. For one path that is a factor of 1.28 to 1.55, while the work differs by a factor of 1.39 to 2.88. For the four on the larger shapes the card showed 2,865 MHz after the profiled calls. The clock was read once after the last batch size of each shape, so the record does not show it during a call.

One median with weights in device memory lies more than 25 percent away from that of December 24. `int4 CUDA` on 8192 by 2048 at batch 1 took 26.0 microseconds here and 19.5 then. Its 200 samples here are not steady, and the medians of its four quarters lie between 21.0 and 29.1.

Microseconds of work of the kernels alone with cached weights, with its ratio to the time of the [counted reads](model.md#reads-inside-a-multiprocessor):

| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| `int4 CUDA` | 2048 by 2048 | 2.6 (3.63) | 3.3 (2.28) | 5.9 (2.07) | 11.5 (2.00) | 23.1 (2.02) |
| `int4 CUDA` | 8192 by 2048 | 5.3 (1.85) | 7.2 (1.25) | 13.3 (1.17) | 25.7 (1.12) | 51.3 (1.12) |
| `int4 CUDA` | 2048 by 8192 | 4.8 (1.68) | 7.6 (1.33) | 13.3 (1.16) | 24.4 (1.07) | 48.5 (1.06) |
| `int4 Triton` | 2048 by 2048 | 50.8 (0.99) | 30.0 (0.87) | 36.7 (1.07) | 55.5 (1.08) | 53.7 (1.04) |
| `int4 Triton` | 8192 by 2048 | 201.8 (0.98) | 122.2 (0.89) | 145.8 (1.06) | 219.0 (1.06) | 212.4 (1.03) |
| `int4 Triton` | 2048 by 8192 | 207.1 (1.01) | 123.7 (0.90) | 150.1 (1.09) | 221.4 (1.08) | 214.2 (1.04) |
| `int4 torch` | 2048 by 2048 | 3.4 | 3.4 | 3.5 | 6.1 | 9.0 |
| `int4 torch` | 8192 by 2048 | 5.2 | 5.3 | 5.8 | 9.5 | 22.8 |
| `int4 torch` | 2048 by 8192 | 6.0 | 7.6 | 9.5 | 13.4 | 37.4 |
| `int8 CUDA` | 2048 by 2048 | 1.5 (4.30) | 2.4 (3.40) | 3.5 (2.42) | 7.6 (2.66) | 12.9 (2.26) |
| `int8 CUDA` | 8192 by 2048 | 4.7 (3.29) | 5.3 (1.87) | 7.8 (1.37) | 14.7 (1.28) | 29.0 (1.27) |
| `int8 CUDA` | 2048 by 8192 | 5.1 (3.56) | 6.9 (2.40) | 9.1 (1.59) | 16.6 (1.45) | 29.1 (1.27) |
| `int8 Triton` | 2048 by 2048 | 48.0 (0.93) | 27.6 (0.80) | 34.2 (1.00) | 52.0 (1.01) | 50.2 (0.97) |
| `int8 Triton` | 8192 by 2048 | 200.1 (0.97) | 119.4 (0.87) | 143.1 (1.04) | 215.3 (1.05) | 208.0 (1.01) |
| `int8 Triton` | 2048 by 8192 | 202.3 (0.98) | 119.8 (0.87) | 146.0 (1.06) | 217.5 (1.06) | 209.2 (1.02) |
| `bf16 matmul` | 2048 by 2048 | 5.8 | 9.0 | 9.5 | 10.7 | 11.6 |
| `bf16 matmul` | 8192 by 2048 | 34.0 | 9.9 | 10.1 | 12.3 | 12.7 |
| `bf16 matmul` | 2048 by 8192 | 32.5 | 28.6 | 28.7 | 29.1 | 30.4 |

At batch 16 the work of `int4 CUDA` takes 1.79, 1.77 and 1.67 times as long as that of `int8 CUDA`, in the order of the table, and 1.58, 1.78 and 1.66 times in the whole calls. By the rule of [model.md](model.md#what-the-card-is-busy-with) a ratio between 1.5 and 2.5 on all three shapes speaks for the counted reads. If arithmetic were the limit, both kernels would need about the same time. The records before this run already had ratios of 1.45 to 1.85, so the agreement was expected and is weak evidence.

With the kernels alone the counted reads explain the amount of the work in 6 of the 30 CUDA cases, and with the whole calls in 17. The 6 are `int4 CUDA` on the two larger shapes from batch 4 on, with 1.06 to 1.17 times the count. On 8192 by 2048 at batch 2 it has 1.2535, just outside the limit. On 2048 by 2048 its work takes 2.00 to 3.63 times the count, and 0.98 to 1.26 times in the whole calls. The count assumes 2,865 MHz, so a lower clock under the profiler would raise the first ratio. The work of `int8 CUDA` takes at least 1.27 times the count with the kernels alone and at least 1.20 times in the whole calls. For the Triton kernels the work lies within 25 percent of the count in all 30 cases, and in 28 of them in the whole calls.

The arithmetic is too short to explain the work at batch 8 and 16 if it runs at the greatest rates of the card. By that count it takes 1.7 to 13.4 microseconds there ([model.md](model.md#arithmetic-in-the-cuda-kernels)). The work of the two kernels takes 2.1 to 6.9 times as long with the kernels alone and 2.0 to 4.1 times in the whole calls. At batch 16 the arithmetic of `int4 CUDA` takes 1.06 times as long as that of `int8 CUDA`, and its work 1.67 to 1.79 times. Whether it runs at those rates was not measured, but the two kernels do nearly the same amount of it. At batch 1 the count reaches 79 percent of the work in the whole calls and settles nothing. It was added on December 30, 2026, after the record had been read.

Some of the work belongs to the rows and not to the columns, and the count leaves it out. A call on 8,192 rows and only 128 columns at batch 16 took 19.2 microseconds longer than the smallest call with `int4 CUDA` and 15.4 with `int8 CUDA`, as whole calls without the profiler. The layer of 8192 by 2048 has 16 times as many columns, and its work took 50.0 and 28.1 microseconds in the whole calls. The count and the time of the narrow call add up to 64.9 and 38.3 microseconds, more than the work of the layer. The two overlap, or the count is too high. At the end of each row both kernels add up the sums of 32 threads for every vector and write one result for each. Whether this is what takes the time was not measured.

The run timed the narrow calls to bound what the profiler adds. In the profiler the same two calls took 22.4 and 18.0 microseconds longer than the smallest call, which is the upper estimate of model.md. A comparison added after the run gives less. In the profiler the work of a narrow call of the CUDA kernels came out at most 3.2 microseconds longer than in the whole calls. For a layer it was at most 1.7 on the two larger shapes and 9.2 on 2048 by 2048.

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

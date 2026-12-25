# Bandwidth model

This page states how long each kernel is predicted to take. It was written before any kernel existed and before anything was timed. The sections on weights and the cache and on timing the kernels, and the limit on cached activations, were added on December 23, 2026, after the first kernels had been written and still before anything was timed. The section on timing a decode step, the two limits that concern it and the section on explaining a miss were added on December 24, 2026, also before the time of any kernel had been read. The prediction for a decode step replaced an earlier one, which covered the seven replaced layers only and counted `F` once for each of 168 calls. The prediction for one call of one linear layer is

```
seconds = F + bytes / B
```

`B` is the measured copy bandwidth of the card in bytes per second. `F` is the launch floor, the time of a call that moves almost nothing. Both come from the protocol below. `bytes` comes from the table below. No constant is fitted to a kernel time.

## Bytes moved

For a matrix of `m` rows and `n` columns and a batch of `b` vectors, the model counts

```
weights          int4: m n / 2 + 4 m n / 128     int8: m n + 2 m     bf16: 2 m n
activations in   2 b n
activations out  2 b m
```

The 4 bit term holds two weights in a byte, with a `bfloat16` scale and offset for each group of 128. The 8 bit term holds one byte for each weight and a `bfloat16` scale for each row.

The model assumes that a call reads each weight from device memory once for the whole batch and reads each activation once. It ignores arithmetic, caches and the division of work among threads. At large batches a kernel may be limited by arithmetic, and the model will then predict too short a time.

## Predicted bytes

The rows by columns shapes are the three in [choices.md](choices.md). The seconds for a row follow from its bytes, `B` and `F`, and are written by a script into the calibration record before any kernel is timed. The record of December 24, 2026 is [bandwidth-20261224.json](../results/bandwidth-20261224.json).

| Format | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| `int4` | 2048 by 2048 | 2,236,416 | 2,244,608 | 2,260,992 | 2,293,760 | 2,359,296 |
| `int4` | 8192 by 2048 | 8,933,376 | 8,953,856 | 8,994,816 | 9,076,736 | 9,240,576 |
| `int4` | 2048 by 8192 | 8,933,376 | 8,953,856 | 8,994,816 | 9,076,736 | 9,240,576 |
| `int8` | 2048 by 2048 | 4,206,592 | 4,214,784 | 4,231,168 | 4,263,936 | 4,329,472 |
| `int8` | 8192 by 2048 | 16,814,080 | 16,834,560 | 16,875,520 | 16,957,440 | 17,121,280 |
| `int8` | 2048 by 8192 | 16,801,792 | 16,822,272 | 16,863,232 | 16,945,152 | 17,108,992 |
| `bf16` | 2048 by 2048 | 8,396,800 | 8,404,992 | 8,421,376 | 8,454,144 | 8,519,680 |
| `bf16` | 8192 by 2048 | 33,574,912 | 33,595,392 | 33,636,352 | 33,718,272 | 33,882,112 |
| `bf16` | 2048 by 8192 | 33,574,912 | 33,595,392 | 33,636,352 | 33,718,272 | 33,882,112 |

One decode step runs four layers of 2048 by 2048, two of 8192 by 2048 and one of 2048 by 8192 in each of 24 decoder layers. If each of these 168 calls waited for the card, they would take 168 times `F` plus the sum of the bytes over `B`. At batch 1 the bytes are 857,899,008 for `int4`, 1,614,151,680 for `int8` and 3,223,486,464 for `bf16`. These cover the seven replaced layers only. The prediction for a whole step is under [Timing a decode step](#timing-a-decode-step).

## Calibration protocol

`scripts/measure_bandwidth.py` is the protocol. It runs with the machine's lock held, on a clean tree, and writes a new results file that names the commit it ran from.

1. Bandwidth: copy 1 GiB of `bfloat16` from one device tensor to another, then wait for the card. After 10 warmup copies, take 50 samples. `B` is 2 GiB, the bytes read and written, divided by the median less `F`, so that the launch is not counted twice.
2. Launch floor: add 1 to a tensor of one element, then wait for the card, with the same warmup and sample counts. `F` is the median.
3. Write the predicted seconds of every case on this page, for single calls and for decode steps.
4. Record every sample, the driver, CUDA, torch and `triton-windows` versions, the Windows version and the card's load before the run and after the script has freed its buffers. The script does not refuse a busy card, so the load is part of the record.

A test computes `B`, `F` and every prediction again from the samples in the record and compares them with the values it holds.

A kernel is later timed the same way, one call followed by a wait for the card, so that `F` covers the same overhead in both.

## Weights and the cache

The weights of one layer take between 2.2 and 33.6 MB, and the L2 cache of an RTX 4090 holds 73,728 KB of 1,024 bytes, or 75.5 MB ([NVIDIA Ada GPU Architecture](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), specification table). A timing that calls one layer again and again could therefore read the weights from the cache from the second call on, while the model divides their bytes by the bandwidth of device memory. A decode step does not repeat a layer. It reads the weights of 168 layers one after another, which is 856 MB in 4 bits and more in the other formats.

A kernel timing therefore holds several copies of the layer's weights and reads a different copy in each call, in a fixed order. Between two reads of the same copy, all the other copies are read. The number of copies is the smallest for which those others hold at least four times the size of the cache. A cache that drops the data left unused for the longest time then holds nothing of the next copy. The whitepaper does not give the rule the card follows. Under any rule, less than a quarter of the weights read over many calls can come from the cache, because the copies together hold more than four times its size.

| Format | Rows by columns | Bytes of one copy | Copies |
|---|---|---|---|
| `int4` | 2048 by 2048 | 2,228,224 | 137 |
| `int4` | 8192 by 2048 | 8,912,896 | 35 |
| `int4` | 2048 by 8192 | 8,912,896 | 35 |
| `int8` | 2048 by 2048 | 4,198,400 | 73 |
| `int8` | 8192 by 2048 | 16,793,600 | 19 |
| `int8` | 2048 by 8192 | 16,781,312 | 19 |
| `bf16` | 2048 by 2048 | 8,388,608 | 37 |
| `bf16` | 8192 by 2048 | 33,554,432 | 10 |
| `bf16` | 2048 by 8192 | 33,554,432 | 10 |

The largest set takes 336 MB on the card. The same rule applies to every kernel and to the `torch.matmul` baseline, for each of the three layer shapes.

## Timing the kernels

`scripts/time_kernels.py` applies this protocol to the kernels. It takes the committed calibration record, copies each prediction from it and refuses a record that is not part of the history it runs from. It also refuses a CUDA library that was built from other sources than those in `csrc`. Six paths are timed for every layer shape and batch size.

Before the first timing of a shape, each path is called once for every batch size and then runs for one second without being timed. Triton compiles its kernels in those first calls, and the card may lower its clocks while it waits. The card's clocks and load are recorded after each shape.

| Path | Weights | What runs |
|---|---|---|
| `int4 CUDA`, `int4 Triton` | 4 bit | The two kernels of this project |
| `int4 torch` | The same integers in 4 bits, in the layout of torch | `torch._weight_int4pack_mm`, an internal function of PyTorch |
| `int8 CUDA`, `int8 Triton` | 8 bit | The two kernels of this project |
| `bf16 matmul` | `bfloat16` | `torch.matmul`, the 16 bit baseline |

Each path is also timed on a matrix of 8 rows and 128 columns. Such a call moves less than 3 kB and reads one copy of the weights again and again, probably from the cache. Its time shows what one call of that path costs. It is recorded to help explain a miss and does not enter a prediction.

## Timing a decode step

`scripts/time_decode.py` runs the chosen model with each of the six paths in its 168 replaced layers. The code that runs the model is described in [decoder.md](decoder.md). The script copies every prediction from the committed calibration record, where they are written before any kernel is timed. It refuses a record without them, and it refuses a model whose files do not have the SHA-256 of the revision in [choices.md](choices.md).

For a batch of `b`, the model first reads `b` prompts of 128 random tokens in one pass. It then decodes one token at a time for all `b` rows, always the token with the highest score. The first 10 steps are not timed and the next 50 are the samples. Tokens per second are `b` divided by the median sample. The time of the prompt is not part of it. Before the first result of a path counts, every batch size has run once in full, because Triton compiles its kernels in those steps and the card may lower its clocks meanwhile.

The prediction for a step is `F` plus its bytes over `B`. `F` enters once, because only the last call of a step is followed by a wait. The bytes are those of the replaced layers, 201,326,592 bytes of the output layer and 196,608 bytes for each token in the cache and each row of the batch. The table counts 163 tokens in the cache, as many as at the middle sample. The other operations read and write about 50 vectors of 2,048 numbers for each row in each layer. That is 5 MB for each row and at most 5 percent of a step, and it is not counted.

| Format | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|
| `int4` | 1,091,272,704 | 1,125,580,800 | 1,194,196,992 | 1,331,429,376 | 1,605,894,144 |
| `int8` | 1,847,525,376 | 1,881,833,472 | 1,950,449,664 | 2,087,682,048 | 2,362,146,816 |
| `bf16` | 3,456,860,160 | 3,491,168,256 | 3,559,784,448 | 3,697,016,832 | 3,971,481,600 |

A step reads 2,365,587,456 bytes less with `int4` than with `bf16`, and 1,609,334,784 bytes less with `int8`, at every batch size. The predicted saving of a format is this difference over `B`. The measured saving is the median step in 16 bits less the median step of the path at the same batch size. A step or a saving that is more than 25 percent away from its prediction is a miss, and the results page has to give a reason for it or state that it is not explained.

Python launches the work of a step and the card runs it. A step that takes longer to launch than to run leaves the card waiting, and then fewer bytes cannot make it shorter. Each sample therefore holds two times, one when the last call of the step was launched and one when the card had finished. When the median of the first time alone is longer than the prediction, no kernel could have met the prediction. The record marks such a step and every saving that uses one.

## Explaining a miss

This section was written on December 24, 2026, after the calibration and before the time of any kernel had been read. A timing made on that day was set aside unread, because another program was using the card.

A median more than 25 percent away from its prediction is a miss. `F` is the time of one particular short call, the addition to one number. A path may need longer than that for any call at all, and the calls on the matrix of 8 rows and 128 columns show how long. Let `C` be their median for the path. A miss is explained by the cost of a call when the timing lies within 25 percent of

```
C + bytes / B
```

For example, let a prediction of 20 microseconds hold 10 for `F`, and let the path take 30 for its smallest call. The time with its own call is then 40 microseconds. A timing of 35 is a miss that this explains, and a timing of 60 is not.

The rule says where the time went and not that the bandwidth model holds. When `C` is much larger than `bytes / B`, the 25 percent are mostly a part of `C`, and the bytes could take several times as long as predicted without breaking the rule. In the example they may take up to 20 microseconds, twice the prediction. The table of the timings therefore shows `C` beside every row. It marks a miss explained by the cost of a call with `c` and one that is not explained with `n`.

A decode step waited for its launches when the record marks it and its time lies within 25 percent of the median time of launching it. A step can wait and still be no miss. A step that is a miss is explained by launches when it waited for them.

Waiting makes a step longer. It makes a saving smaller when the step with fewer bytes waits, and larger when the 16 bit step does. A saving that is too small is therefore explained by launches only when the step with fewer bytes waited, and a saving that is too large only when the 16 bit step waited.

Every other miss is listed as not explained, unless a further measurement gives a reason. Such a reason comes after the timing, and the results page has to say so. The tables of the steps and the savings mark a miss explained by launches with `l` and one that is not explained with `n`. [`report.py`](../src/quantized_decode_kernels/report.py) applies the rules for the kernels, the steps and the savings.

## Limits

A timing reads the same activations and may write its result to the same place in every call, so both are likely to be in the cache. In a decode step the activations are likely to be there too, because the layer before has just written them. The model counts activations and results at the bandwidth of device memory. They are at most 5.6 percent of the bytes of a call, for `int4` at 2048 by 2048 and batch 16.

How the card replaces cached data is not known, so a part of the weights, less than a quarter, may still be read from the cache.

The prediction of a step assumes that the card never waits between two kernels. One microsecond of waiting for each of the 580 launches would add 0.58 ms.

The decode step is timed with 138 to 187 tokens in the cache. Attention reads more with every token, so a step later in a longer text takes more time.

A copy reads and writes in equal parts, while a matrix product mostly reads. The measured `B` is for one card under Windows with other processes able to use it.

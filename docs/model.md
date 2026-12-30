# Bandwidth model

This page states how long each kernel is predicted to take. It was written before any kernel existed and before anything was timed. The sections on weights and the cache and on timing the kernels, and the limit on cached activations, were added on December 23, 2026, after the first kernels had been written and still before anything was timed. The section on timing a decode step, the two limits that concern it and the section on explaining a miss were added on December 24, 2026, also before the time of any kernel had been read. The section on splitting a miss was added on December 25, 2026, after the first times had been read, and the one on calls with cached weights on December 26, after the record of that split had been read. What was added after that carries its own date. The prediction for a decode step replaced an earlier one, which covered the seven replaced layers only and counted `F` once for each of 168 calls. The prediction for one call of one linear layer is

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

Every other miss is listed as not explained, unless a [further measurement](#splitting-a-miss) gives a reason. Such a reason comes after the timing, and the results page has to say so. The tables of the steps and the savings mark a miss explained by launches with `l` and one that is not explained with `n`. [`report.py`](../src/quantized_decode_kernels/report.py) applies the rules for the kernels, the steps and the savings.

## Splitting a miss

This section was written on December 25, 2026, after the times of December 24 had been read and before the run it describes. The record of December 24 leaves 38 kernel timings without a reason. [`scripts/time_parts.py`](../scripts/time_parts.py) takes a call apart to find one. It measures three things for each of the six paths.

1. The cost of a call. On December 24 the smallest call of `int4 Triton` still took about 165 microseconds after a second of calls and then fell to about 75. The smallest call is therefore timed in windows of 200 calls for at least 5 seconds, and on until the medians of the last ten windows lie within 10 percent of each other, for at most 30 seconds. A call that stays slow for longer than the 5 seconds could still pass as settled. The last window counts, and the record keeps the median of every window. Every sample holds the time at which the call was launched and the time at which the card had finished. The call on 2048 by 2048 at batch 1 is timed in the same way.
2. The work on the card. Two CUDA events enclose 20 calls, and their difference divided by 20 is one sample. The card records the time of an event when it reaches it, on its own clock and with a resolution of about 0.5 microseconds ([CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cuda-gpu-timers)). The card first copies 4 GiB, and all 20 calls are launched while it does. A sample is thrown away if the card reached the first event before the last call was launched, and the next copy is longer. No sample therefore contains a wait for a launch. Windows may hand the launches to the card in several portions, and a pause between two portions would count as work. Each of the 90 cases has 20 samples. The work of a call is the median less the median of the smallest call, measured in the same way.
3. The same work with one copy of the weights, which stays in the L2 cache. The largest copy has 33.6 MB and the cache 75.5 MB. If a call takes as long with cached weights as with weights in device memory, the bandwidth of device memory is not what limits it.

The whole call on 2048 by 2048 at batch 1 checks the parts. The results page has to set it beside the sum of the cost of a call and the work on the card.

### Reads inside a multiprocessor

A multiprocessor holds its L1 cache and its shared memory in 32 banks. Each bank gives one word of 4 bytes per clock, and lanes of a warp that ask one bank for different words are served one after the other ([CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html), on shared memory). [Han and Talbot](https://doi.org/10.48550/arxiv.2611.23022) measured loads on three other NVIDIA cards, the V100, the A100 and the H100. In their preprint the same conflicts occur for global loads that hit the L1 cache, a load of 16 bytes is served for groups of neighbouring lanes with the conflicts of the groups added up, and a multiprocessor makes at most one bank access per clock. It reaches that rate only while it serves two loads at once. An RTX 4090 was not among their cards.

The count here assumes that this holds for the RTX 4090, that every multiprocessor always has two loads to serve and that a group has eight lanes, which together ask for 128 bytes. A group then takes as many clocks as its busiest bank has different words to give. A load without conflicts takes 4 clocks for a warp. The count also assumes that the CUDA kernels find their activations in the L1 cache. At 8,192 columns and batch 16 these take 256 KB, and whether all of them stay there is not known.

In `int4 CUDA` the activations of neighbouring lanes start 64 bytes apart, because each lane holds 32 weights. Eight lanes cover 512 bytes, and four of them meet in every bank they use. An activation load takes 16 clocks. In `int8 CUDA` the lanes start 32 bytes apart and the load takes 8. Both kernels do the same arithmetic with an activation and read the same number of activations, so the count predicts twice the time for `int4 CUDA` where these loads are the limit.

The Triton kernels copy 128 rebuilt weights of each of eight rows and 128 activations of each vector to shared memory, and `tl.dot` reads them back in 16 byte loads. The rows start 512 bytes apart, and so do the vectors. Lanes that read different rows therefore always meet in the same bank. At batch 1 the eight lanes of a group read eight rows and one vector, and a load of weights with its load of activations takes 32 + 4 = 36 clocks. At batch 2 they read four rows and two vectors, which takes 16 + 8 = 24. At batch 4 it is 24 again, and at batch 8 and 16 it is 4 + 32 = 36. Each of the 128 threads of a block makes 32 such pairs of loads for every 128 columns.

The predicted time is the count divided by 128 multiprocessors and by 2,865 MHz, the clock that the record of December 24 shows in 16 of 18 readings under load. In microseconds:

| Path | Rows by columns | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Batch 16 |
|---|---|---|---|---|---|---|
| `int4 CUDA` | 2048 by 2048 | 0.7 | 1.4 | 2.9 | 5.7 | 11.4 |
| `int4 CUDA` | 8192 by 2048 | 2.9 | 5.7 | 11.4 | 22.9 | 45.7 |
| `int4 CUDA` | 2048 by 8192 | 2.9 | 5.7 | 11.4 | 22.9 | 45.7 |
| `int4 Triton` | 2048 by 2048 | 51.5 | 34.3 | 34.3 | 51.5 | 51.5 |
| `int4 Triton` | 8192 by 2048 | 205.9 | 137.2 | 137.2 | 205.9 | 205.9 |
| `int4 Triton` | 2048 by 8192 | 205.9 | 137.2 | 137.2 | 205.9 | 205.9 |
| `int8 CUDA` | 2048 by 2048 | 0.4 | 0.7 | 1.4 | 2.9 | 5.7 |
| `int8 CUDA` | 8192 by 2048 | 1.4 | 2.9 | 5.7 | 11.4 | 22.9 |
| `int8 CUDA` | 2048 by 8192 | 1.4 | 2.9 | 5.7 | 11.4 | 22.9 |
| `int8 Triton` | 2048 by 2048 | 51.5 | 34.3 | 34.3 | 51.5 | 51.5 |
| `int8 Triton` | 8192 by 2048 | 205.9 | 137.2 | 137.2 | 205.9 | 205.9 |
| `int8 Triton` | 2048 by 8192 | 205.9 | 137.2 | 137.2 | 205.9 | 205.9 |

[`banks.py`](../src/quantized_decode_kernels/banks.py) computes the table. For the CUDA kernels it counts the loads of activations and for the Triton kernels the loads of `tl.dot`. A test on the card reads the addresses out of the code that Triton compiled and finds the same count. The other accesses to shared memory in that loop would add at most 5 percent. The loads of weights are not counted for the CUDA kernels. They would add a quarter to the count of `int8 CUDA` at batch 1, a sixteenth to that of `int4 CUDA`, and less at larger batches.

This rule was found by looking for a count that fits the times of December 24, so its agreement with them is no evidence. The new run times the same kernels in another way. Where the count already fits a time of December 24, as it does for most Triton cases, agreement with the new run is expected and is no independent test. The run is new evidence for the CUDA kernels at small batches, where reading the weights hid the other work. A kernel with another layout in memory and a time predicted for it would test the rule itself.

The counted reads explain the work of a call when the work with cached weights, divided by the count, lies between 0.75 and 1.25.

### The mark of a split miss

Let `C` be the median of the last window of the smallest call and `W` the work of a call with cached weights. A call takes its cost and then the longer of its two kinds of work:

```
C + max(W, bytes / B)
```

A miss of December 24 that lies more than 25 percent away from this is not explained. One that lies within 25 percent of it keeps the mark `c` if the rule of the section above explains it with this `C`, because the timing then fits without the work on the card. That mark does not say that the work was short. The others are explained by work on the card and have the mark `w`. A path whose smallest call did not settle within 30 seconds has no `C`, and its misses are not explained.

`C` and `W` come from a later run than the timings they explain, and the results page has to say so. As with the mark `c`, a `C` much larger than `W` leaves most of the 25 percent to `C`, and `W` could then be wrong by much more.

The mark `w` says that the card was busy for that long without reading weights from device memory. What it was busy with is a second question, which the counted reads may answer. They are not counted for `int4 torch` and `bf16 matmul`, whose code belongs to other projects.

## Calls with cached weights

This section was written on December 26, 2026, after the [record of the parts](../results/parts-20261226.json) had been read and before the run it describes. That record leaves 12 kernel timings without a reason. Eleven of them belong to `int4 CUDA`, `int8 CUDA` and `int4 torch`, whose work on the card it could not show, because many of its samples contain extra time between the two events.

[`scripts/time_cached.py`](../scripts/time_cached.py) measures the work of a call in two other ways, for the six paths, the three layer shapes and the five batch sizes.

1. The whole call. It is timed as the kernels were on December 24, one call followed by a wait for the card, with 200 samples for each case. One set of samples reads a single copy of the weights, which stays in the L2 cache. Another reads the copies listed under [Weights and the cache](#weights-and-the-cache). The smallest call is timed until it settles, as in the section above. The work `W` of a call is its median with cached weights less the median `C` of the smallest call. The launch and the wait are part of both. They cancel as far as they take the same time in both calls and do not overlap the work.
2. The kernels alone. `torch.profiler` reads the start and the end of each kernel on the card from CUPTI, the profiling interface of NVIDIA. It records 1,000 calls of each case, again with a wait after each call, and the last 50 count. The card may lower its clocks while the profiler starts, and the calls before them give it time to raise them again. The record keeps the median of every 100 calls, so a drift would show. The time of a call is the sum over its kernels, and its work is the median less that of the smallest call.

CUPTI adds code to the blocks of a kernel to take these times, and NVIDIA states that this can add much time to a short kernel with many blocks ([CUPTI documentation](https://docs.nvidia.com/cupti/main/main.html), on the overhead of tracing). The CUDA kernels have a block for every eight rows, which makes 256 or 1,024 for the three layer shapes. The run therefore also times calls on 2,048 and on 8,192 rows with 128 columns, at batch 1 and 16. Such a call starts as many blocks as a call on a layer and gives them almost no work. Its time beyond that of the smallest call is an upper estimate of what CUPTI added. A trial before this section was written showed that the profiler reports every kernel on this card. It timed other shapes than this run, and no record of it was kept.

The profiler starts after the last whole call has been timed, so it cannot make those calls slower.

The [mark of a split miss](#the-mark-of-a-split-miss) keeps its rule, with the `C` of this run. The rule is applied twice, once with the `W` of the whole calls and once with the `W` of the kernels alone. A miss has a reason only if both give the same one. The marks are set again for all 46 misses, and the results page lists every mark that changes. The table of the marks uses the `W` of the kernels alone. The page also says where the `W` of the whole calls is more than 25 percent away from it, and which medians with weights from device memory are more than 25 percent away from those of December 24.

### What the card is busy with

The mark `w` does not name the work. For the CUDA kernels at batch 8 and 16 the bandwidth model names arithmetic as a possible limit, and the [counted reads](#reads-inside-a-multiprocessor) are another. The arithmetic for each activation is the same in both CUDA kernels, and so is the number of activations. If it is the limit, `int4 CUDA` and `int8 CUDA` need about the same `W` for the same shape and batch size. If the counted reads are the limit, `int4 CUDA` needs twice as much.

The comparison uses batch 16, where a kernel makes the most activation loads for each load of weights, and the `W` of the kernels alone. Both kernels have the same number of blocks, so the time that CUPTI adds moves the ratio towards 1. A ratio between 1.5 and 2.5 on all three shapes speaks for the counted reads. One between 0.75 and 1.25 on all three speaks against them and for a cost that is the same for each activation. Arithmetic is such a cost, and so are activation loads that take equally long in both kernels. Any other outcome leaves the question open. The counted reads explain the amount of `W` under the same condition as above, when `W` divided by the count lies between 0.75 and 1.25. The results page gives the ratios of the whole calls as well.

A part of the outcome is known. The timings of December 24 less the smallest call have ratios of 1.59, 1.74 and 1.51 at batch 16, in the order of the tables, but reading the weights may hide a part of the work there. The shortest samples of the record of the parts, with cached weights, have ratios of 1.45, 1.85 and 1.69. Agreement with the reads is therefore expected and is weak evidence. Only a kernel with another layout in memory, and a time predicted for it first, would test the count itself.

## A step launched from C++

This section was written on December 30, 2026, after the decode steps of December 24 had been read and before the run it describes. All 30 of those steps are misses. Python needed longer to launch each of them than reading its bytes is predicted to take, and 24 of them ended within 25 percent of that launch time. A step with `int4 CUDA` at batch 1 took 7.81 ms to launch and was predicted at 1.29 ms. The 30 steps do not show whether fewer bytes make the model faster when the launches stop being the limit.

[`csrc/step.cpp`](../csrc/step.cpp) launches the whole step from C++ in one call. It calls the same torch functions and the same kernels as [`decoder.py`](../src/quantized_decode_kernels/decoder.py), in the same order, for the four paths without Triton. A step is 580 launches either way. Two things that launch nothing differ. The Python code selects a layer of the cache twice and the C++ code once, and the C++ code calls the CUDA kernels of this project without a lookup of the operator in torch.

The prediction is that a step takes the longer of two times, that of launching it from C++ and that of reading its bytes. The second is the prediction above. For the first time to be the shorter one, a launch has to take less than 7.0 microseconds on average in 16 bits at batch 1, less than 3.8 in 8 bits and less than 2.2 in 4 bits.

The steps of the chosen model are then launched from C++ and timed by the protocol of [Timing a decode step](#timing-a-decode-step). The predicted saving of a path is the predicted step in 16 bits less the predicted step of the path at the same batch size. Where the launches decide for both, the bytes have no part in the difference and no saving is predicted. The page of results then gives the difference without a mark. Every step, and every other saving, that is more than 25 percent away from its prediction is a miss.

The prediction has no term for the work that is left when the last launch returns. In the steps of December 24 that took 0.2 to 0.7 ms with the paths compared here ([results.md](results.md#time-of-one-decode-step)). A step that waits for its launches should take about that much longer than predicted, and at a prediction below 2.8 ms the 0.7 ms alone would make it a miss. Its saving beside a 16 bit step that waits for its bytes should be smaller by the same time.

The launch of an empty kernel is not enough for a prediction. For every kernel the host has to prepare the launch ([CUDA guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html), on graphs), and before that torch has to find the kernel and allocate its result. [TaxBreak](https://doi.org/10.1109/ispass69572.2026.00014) took such times apart. One of its cases is GPT-2 on an H200, with 376 to 394 kernels in a run. Going from Python to the C++ code of torch took 0.50 to 0.68 ms, that code 2.9 to 3.1 ms, and the launches 1.65 to 1.80 ms if each took as long as that of an empty kernel. A step from C++ that calls the same torch functions keeps the last two. The time in torch is the larger of them, so 580 times the launch of an empty kernel would leave out most of the work of the host.

[`scripts/time_launches.py`](../scripts/time_launches.py) measures the launches of a step without timing a step of the chosen model. It runs the same decoder on a random model with as many layers and much smaller matrices, 256 by 256, 512 by 256 and 256 by 512. The step makes the same 580 launches and reads 31 MB of layer weights in 16 bits, which takes 0.04 ms at `B`. Each of the four paths decodes at each of the five batch sizes, once launched from Python and once from C++. The prompt, the 10 steps that are not timed and the 50 samples are those of [Timing a decode step](#timing-a-decode-step), and every case runs once in full before it counts. The median time until the last launch returns is the launch time of the case.

The same run launches a kernel that does nothing 580 times from C++. A step that launches its 580 kernels one by one is not expected to launch faster, so the median of this loop is taken as the floor.

Before the prediction is made, the launch times from Python are compared with those of December 24, 2026 at the same path and batch size. If the two differ by more than 25 percent of the launch time from C++ in that case, the small model does not stand for the chosen one there, and the page says so beside the prediction. On December 24 the card waited for Python. The comparison therefore says nothing about a card that is still busy when the next launch arrives, which can happen with launches from C++. The predictions are added below in a commit of their own, before a step of the chosen model is timed with its launches from C++.

## Limits

A timing reads the same activations and may write its result to the same place in every call, so both are likely to be in the cache. In a decode step the activations are likely to be there too, because the layer before has just written them. The model counts activations and results at the bandwidth of device memory. They are at most 5.6 percent of the bytes of a call, for `int4` at 2048 by 2048 and batch 16.

How the card replaces cached data is not known, so a part of the weights, less than a quarter, may still be read from the cache.

The prediction of a step assumes that the card never waits between two kernels. One microsecond of waiting for each of the 580 launches would add 0.58 ms.

The decode step is timed with 138 to 187 tokens in the cache. Attention reads more with every token, so a step later in a longer text takes more time.

A copy reads and writes in equal parts, while a matrix product mostly reads. The measured `B` is for one card under Windows with other processes able to use it.

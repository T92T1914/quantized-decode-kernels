# Changelog

## 0.1.0, December 25, 2026

The first version. It holds the kernels, the decoder, the bandwidth model with its predictions, and the first measured times and perplexities. Every time and score comes from one NVIDIA RTX 4090 under Windows.

### Contents

1. A 4 bit and an 8 bit weight format with reference quantizers ([choices.md](docs/choices.md)). The offset of a 4 bit group comes from the solver of HQQ.
2. Four kernels, one in CUDA and one in Triton for each format, registered as PyTorch operators ([kernels.md](docs/kernels.md)). The tests hold each one to a bound derived in [tolerance.md](docs/tolerance.md).
3. A decoder that runs SmolLM2 1.7B on six paths, which are the four kernels, the 4 bit kernel of PyTorch and `torch.matmul` in 16 bits ([decoder.md](docs/decoder.md)).
4. A bandwidth model that predicts the time of a call and of a decode step ([model.md](docs/model.md)). Its predictions were committed before the timings.
5. The records in `results/` and the scripts that write them.

### Measured

| Measurement | Result |
|---|---|
| Copy bandwidth of the card | 852 GB/s |
| Launch floor, the time of a call that moves almost nothing | 10.1 microseconds |
| Kernel calls within 25 percent of the prediction | 44 of 90 |
| Decode steps within 25 percent of the prediction | 0 of 30 |
| Tokens per second against 16 bits, `int8 CUDA` | 13 to 24 percent more |
| Tokens per second against 16 bits, `int4 CUDA` | 16 to 22 percent more |
| Perplexity in 16 bits | 9.106 |
| Perplexity of `int8 CUDA` | 9.126, a rise of 0.2 percent |
| Perplexity of `int4 CUDA` | 10.708, a rise of 17.6 percent |

The times are from December 24, 2026, and the calls read 4 bit weights with an earlier rule for the offset, in the same number of bytes. That rule had a perplexity of 11.335.

### Not explained

1. The Triton kernels take 6 to 14 times as long as predicted and decode fewer tokens per second than 16 bits at every batch size. Of their 30 timings, 26 have no reason. The other 4 count as explained by the cost of a call, but the time of that call had not settled.
2. `int4 CUDA` misses its prediction at batch 8 and 16, `int8 CUDA` and the 4 bit kernel of PyTorch at batch 16. These are the other 12 kernel timings without a reason.
3. Six decode steps have no reason, all on the Triton paths. The other 24 waited for Python to launch their calls.

This version contains the [protocol](docs/model.md#splitting-a-miss) and the script that take a call apart to look for these reasons. No such run has been recorded yet.

### Limits

The perplexity comes from one text, which the model has likely seen in training. Each timing was run once.

# Quantized decode kernels

Weight only 4 bit and 8 bit matrix kernels for the decode step of a small open transformer model on one NVIDIA RTX 4090, each written once in CUDA and once in Triton. The kernels take 16 bit activations. They are registered as PyTorch custom operators and used in the model's linear layers. Low precision weights mean fewer bytes moved per generated token and a possible loss in output quality. The project is to measure both. A bandwidth model written before each run is to predict every speed, and each speed is to be reported beside its quality cost.

As of December 30, 2026, the repository holds the [choice of model, text and formats](docs/choices.md), the reference quantizers and the float32 product they define, the [error bounds](docs/tolerance.md) a kernel is held to, the [bandwidth model](docs/model.md), the [CUDA and Triton kernels](docs/kernels.md) for both weight formats, tested against the float32 product on the card, and the [decoder](docs/decoder.md) that runs the model with any of them. It also holds a script for the [perplexity](docs/perplexity.md) of the model in 16 bits and with each kernel. The card's copy bandwidth has been measured, and [its record](results/bandwidth-20261224.json) holds every prediction in seconds. The [perplexity of the model on every path](docs/perplexity.md#result) has been recorded. The [time of each kernel and of a decode step](docs/results.md) stands beside its prediction. A later run took the kernel calls apart. A call of a Triton kernel spends about 60 microseconds on its launch and 22 to 219 on work on the card, and that work takes as long with cached weights as with weights in device memory. A run after that timed the calls with weights that stay in the cache. The CUDA kernels took over 25 percent longer than predicted in 9 calls at batch 8 and 16. In 7 of them the reason is work on the card that remains with cached weights.

[CHANGELOG.md](CHANGELOG.md) lists what version 0.1.0 measures and what it leaves unexplained.

<picture>
<source media="(max-width: 700px)" srcset="docs/figures/times-narrow.svg">
<img src="docs/figures/times-wide.svg" alt="Measured time over predicted time for six paths. The perplexity, the quality cost, is 10.708, 10.710 and 10.706 for int4 CUDA, int4 Triton and int4 torch, 9.126 and 9.127 for int8 CUDA and int8 Triton, and 9.106 in 16 bits. Kernel calls of the CUDA, torch and 16 bit paths take 0.9 to 3 times their prediction, those of the Triton kernels 5.9 to 14 times, and every decode step more than twice.">
</picture>

## Plan

| Step | Work | Status |
|---|---|---|
| 1 | Choose the model, the evaluation text and the quantization format with their licenses. Write the reference quantizer and the float32 reference path with tests | Done |
| 2 | Write the bandwidth model, measure the card's copy bandwidth and commit every prediction | Done |
| 3 | Write the CUDA kernels, register them as PyTorch custom operators and test them | Done |
| 4 | Write the Triton kernels and run the same tests | Done |
| 5 | Time the kernels and the model, and give a reason for every miss over 25 percent or state that it is not explained | Done. [2 of 90 kernel timings and 6 of 30 decode steps](docs/results.md) are misses that are not explained |
| 6 | Publish the results page with a figure of predicted against measured time | Done. [The page](docs/results.md) holds the figure and the [project site](https://t92t1914.github.io/quantized-decode-kernels/) shows it |

## Tests

The tests run with Python 3.11. Without a CUDA card the tests that need one are skipped and the rest run on a CPU.

```
pip install torch==2.14.1
pip install -e ".[test]"
python -m pytest -q
```

[requirements-lock.txt](requirements-lock.txt) records the Windows environment with the CUDA build of torch.

With a CUDA card the CUDA kernels have to be built and Triton has to be installed first, as described under [Build](docs/kernels.md#build).

## Hardware

One NVIDIA RTX 4090 under Windows. Results from this card do not establish performance on any other card or operating system.

## License

The code is under the [MIT License](LICENSE).

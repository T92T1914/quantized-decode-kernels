# Quantized decode kernels

Weight only 4 bit and 8 bit matrix kernels for the decode step of a small open transformer model on one NVIDIA RTX 4090, each written once in CUDA and once in Triton. The kernels take 16 bit activations. They are registered as PyTorch custom operators and used in the model's linear layers. Low precision weights mean fewer bytes moved per generated token and a possible loss in output quality. The project is to measure both. A bandwidth model written before each run is to predict every speed, and each speed is to be reported beside its quality cost.

As of December 24, 2026, the repository holds the [choice of model, text and formats](docs/choices.md), the reference quantizers and the float32 product they define, the [error bounds](docs/tolerance.md) a kernel is held to, the [bandwidth model](docs/model.md), the [CUDA and Triton kernels](docs/kernels.md) for both weight formats, tested against the float32 product on the card, and the [decoder](docs/decoder.md) that runs the model with any of them. It also holds a script for the [perplexity](docs/perplexity.md) of the model in 16 bits and with each kernel. The card's copy bandwidth has been measured, and [its record](results/bandwidth-20261224.json) holds every prediction in seconds. The [perplexity of the model on every path](docs/perplexity.md#result) has been recorded. The [time of one call of each kernel](docs/results.md) stands beside its prediction, and no time of a decode step has been recorded.

## Plan

| Step | Work | Status |
|---|---|---|
| 1 | Choose the model, the evaluation text and the quantization format with their licenses. Write the reference quantizer and the float32 reference path with tests | Done |
| 2 | Write the bandwidth model, measure the card's copy bandwidth and commit every prediction | Done |
| 3 | Write the CUDA kernels, register them as PyTorch custom operators and test them | Done |
| 4 | Write the Triton kernels and run the same tests | Done |
| 5 | Time the kernels and the model, and give a reason for every miss over 25 percent or state that it is not explained | Kernels timed and perplexity recorded, with [38 of 90 timings](docs/results.md) not explained and a reason for 4 more that rests on a call that had not settled. Script for a decode step written |
| 6 | Publish the results page with a figure of predicted against measured time | Not started |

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

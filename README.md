# Quantized decode kernels

Weight only 4 bit and 8 bit matrix kernels for the decode step of a small open transformer model on one NVIDIA RTX 4090, written in CUDA and to be written again in Triton. The kernels take 16 bit activations. The CUDA kernels are registered as PyTorch custom operators, the Triton kernels are to be, and all of them are to be used in the model's linear layers. Low precision weights mean fewer bytes moved per generated token and a possible loss in output quality. The project is to measure both. A bandwidth model written before each run is to predict every speed, and each speed is to be reported beside its quality cost.

As of December 23, 2026, the repository holds the [choice of model, text and formats](docs/choices.md), the reference quantizers and the float32 product they define, the [error bounds](docs/tolerance.md) a kernel is held to, the [bandwidth model](docs/model.md) and the [CUDA kernels](docs/kernels.md) for both weight formats, registered as PyTorch operators and tested against the float32 product on the card. The Triton kernels have not been written, and nothing has been timed or measured.

## Plan

| Step | Work | Status |
|---|---|---|
| 1 | Choose the model, the evaluation text and the quantization format with their licenses. Write the reference quantizer and the float32 reference path with tests | Done |
| 2 | Write the bandwidth model, measure the card's copy bandwidth and commit every prediction | Model and protocol written. Bandwidth not measured |
| 3 | Write the CUDA kernels, register them as PyTorch custom operators and test them | Done |
| 4 | Write the Triton kernels and run the same tests | Not started |
| 5 | Time the kernels and the model, and give a reason for every miss over 25 percent or state that it is not explained | Not started |
| 6 | Publish the results page with a figure of predicted against measured time | Not started |

## Tests

The tests run with Python 3.11. Without a CUDA card the kernel tests are skipped and the rest run on a CPU.

```
pip install torch==2.14.1
pip install -e ".[test]"
python -m pytest -q
```

[requirements-lock.txt](requirements-lock.txt) records the Windows environment with the CUDA build of torch.

With a CUDA card the kernels have to be built first, as described under [Build](docs/kernels.md#build).

## Hardware

One NVIDIA RTX 4090 under Windows. Results from this card do not establish performance on any other card or operating system.

## License

The code is under the [MIT License](LICENSE).

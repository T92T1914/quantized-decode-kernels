# Quantized decode kernels

Weight only 4 bit and 8 bit matrix kernels for the decode step of a small open transformer model on one NVIDIA RTX 4090, each to be written in CUDA and in Triton. Low precision weights mean fewer bytes moved per generated token and a possible loss in output quality. The project measures both: every speed is to be predicted by a bandwidth model written before the run and reported beside the quality it costs.

As of December 23, 2026, the repository holds this description only. No kernel has been written, and nothing has been timed or measured.

## Plan

| Step | Work | Status |
|---|---|---|
| 1 | Choose the model, the evaluation text and the quantization format with their licenses. Write the reference quantizer and the float32 reference path with tests | Not started |
| 2 | Write the bandwidth model, measure the card's copy bandwidth and commit every prediction | Not started |
| 3 | Write the CUDA kernels, register them as PyTorch custom operators and test them | Not started |
| 4 | Write the Triton kernels and run the same tests | Not started |
| 5 | Time the kernels and the model, and give a reason for every large miss or state that it is not explained | Not started |
| 6 | Publish the results page with a figure of predicted against measured time | Not started |

## Hardware

One NVIDIA RTX 4090 under Windows. Results from this card do not establish performance on any other card or operating system.

## License

No license has been chosen yet.

# Decoder

[`decoder.py`](../src/quantized_decode_kernels/decoder.py) runs the model of [choices.md](choices.md) with an exchangeable product in its linear layers. A path is a pair of functions. `store` turns a dense weight matrix into the tensors a kernel reads, and `call` multiplies a batch of vectors by them. The six paths that [model.md](model.md) compares all have this form, so the same code runs the 16 bit baseline and every kernel.

The decoder replaces the seven linear layers in each of the 24 decoder layers, 168 in total. The token embedding, the normalization, the attention product and the output layer are the same for every path and stay in the 16 bits of the checkpoint.

## Launches in one step

On December 24, 2026 a step of `int4 CUDA` at batch 1 took 8.01 ms, against a predicted 1.29. Python needed 7.81 ms to launch its work, so fewer bytes could save little.

One decode step with 24 layers takes 580 launches in this decoder, for every path and every batch size in [model.md](model.md). In `transformers` 5.27.1 it takes 1,030 with the default cache and 1,181 with a cache of 64 fixed positions. The PyTorch profiler counted them on a small random model. The chosen model at batch 1 gave the same three counts. The launch floor `F` of [model.md](model.md) is the time of one launch and of the wait for the card after it. In the [timed decode steps](results.md#time-of-one-decode-step) a launch without that wait took 12 to 17 microseconds on average with the CUDA, `torch` and 16 bit paths and 27 to 32 with the Triton paths.

`transformers` remains the reference for the scores. With the chosen checkpoint converted to float32, both gave identical scores for a sentence of 14 tokens on a CPU on December 24, 2026. This check is not part of the tests.

[`csrc/step.cpp`](../csrc/step.cpp) launches the same step from C++ in one call, for the four paths without Triton. It takes the tensors of the decoder and of the cache as arguments and returns the next token. All launches happen inside that call, so the step runs no Python code between them. The prompt still goes through the Python decoder. [model.md](model.md#a-step-launched-from-c) says how its launches are timed and how the step is predicted.

## One step

A decode step takes one token for each row of the batch. In each layer it

1. normalizes the hidden state and multiplies it by `q_proj`, `k_proj` and `v_proj`,
2. turns the queries and keys by the angle of their position,
3. writes the new key and value into the cache and lets the query look at everything stored so far,
4. multiplies the result by `o_proj` and adds it to the hidden state,
5. normalizes again, multiplies by `gate_proj` and `up_proj`, and multiplies their combination by `down_proj`.

The cache is allocated once for a fixed number of positions. The rotation of step 2 swaps the two halves of a vector and multiplies them by a sine that already carries its sign. That is three launches for each tensor. The usual form negates one half, joins the two again and adds two separate products, which is five.

A prompt goes through the same steps, with a mask that hides later tokens. All its positions pass a kernel as one large batch, so a prompt of 128 tokens in each of 16 rows is a batch of 2,048 vectors.

## What the tests cover

The tests in [`tests/test_decoder.py`](../tests/test_decoder.py) use a random model with three layers and run on the CPU.

1. The scores equal those of `transformers` within 1e-5 of the largest score, in float32.
2. One token at a time through the cache gives the same scores as the whole text at once.
3. A step multiplies by each layer once, in the shapes and numbers that the bandwidth model counts.
4. A setting in `config.json` that the decoder does not implement raises an error, and so does a text that is longer than the cache or the model allows.

The tests in [`tests/test_decoder_paths.py`](../tests/test_decoder_paths.py) need the card. They decode with every path and compare its scores with those of a decoder that computes the float32 product of [tolerance.md](tolerance.md) on the same quantized weights. The two differ by less than 1 percent of the length of the score vector. The 8 bit weights alone move the scores by more than that and the 4 bit weights by much more, so a path that read other weights than its own would fail.

The tests in [`tests/test_cpp_step.py`](../tests/test_cpp_step.py) need the card too. On a random model with three layers, 20 steps launched from C++ give the same tokens and the same cache as the Python decoder, to the bit, for each of the four paths at batch 1, 3 and 16. On one with 24 layers both ways launch the same 580 kernels in the same order at every batch size of [model.md](model.md), and neither waits for the card before the step ends.

## Limits

The decoder implements the settings of the chosen checkpoint and no others. It has no sampling, no stop at the end of a text and no batching of prompts with different lengths. It is not a server.

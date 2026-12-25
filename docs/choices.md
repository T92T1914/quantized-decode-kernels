# Model, evaluation text and quantization formats

This page fixes the model, the text and the two weight formats of the project. The choices date from December 23, 2026, except the [offset of the 4 bit format](#the-offset), which changed on December 25. Sizes and licenses were read from the Hugging Face pages linked below on December 23.

## Model

[SmolLM2 1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B), the base model, at revision `effd688a12921b4cc83e3312b6feb579f70f9c71`. License: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The download needs no sign in, and the license places no condition on publishing measurements.

The checkpoint holds 1,711,376,384 parameters in `bfloat16`, about 3.4 GB, which fits on a 24 GB RTX 4090 without quantization. It has the Llama architecture with 24 decoder layers, hidden size 2048, intermediate size 8192, 32 attention heads and a vocabulary of 49,152 tokens. The linear layers have no bias.

| Linear layer in each decoder layer | Output by input size |
|---|---|
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | 2048 by 2048 |
| `gate_proj`, `up_proj` | 8192 by 2048 |
| `down_proj` | 2048 by 8192 |

The kernels replace these seven layers in all 24 decoder layers, 1,610,612,736 weights in total. The output layer shares its weights with the token embedding and stays in 16 bits.

## Evaluation text

The test split of `wikitext-2-raw-v1` from [WikiText](https://huggingface.co/datasets/Salesforce/wikitext), at revision `b08601e04326c79dfdd32d625aee71d232d685c3`. License: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and [GFDL](https://www.gnu.org/licenses/fdl.html). The download needs no sign in. The repository does not copy the text.

The model is likely to have seen Wikipedia text in training. The perplexity on this split therefore compares precisions on the same text and is not a measure of performance on unseen text.

## Activations

Activations are `bfloat16`, the type the checkpoint stores. The 16 bit baseline is `torch.matmul` on the same type.

## 4 bit weights: group wise asymmetric affine

Each row of a weight matrix is cut along the input dimension into groups of 128 weights. Every input size above is a multiple of 128. For a group with minimum `m`, maximum `t` and offset `b`:

```
s = (t - m) / 15
u = round((w - b) / s)        clipped to 0 .. 15
w_hat = s * u + b
```

A group whose weights are all equal takes `s = 0`, `u = 0` and `b = m`. Two weights share each byte, and each group stores `s` and `b` as `bfloat16`. This is 0.53125 bytes per weight, against 2 for the baseline.

This is a known format, rounding to nearest with a scale and offset for each group. GPTQ ([Frantar et al.](https://doi.org/10.48550/arxiv.2210.17323)) also quantizes 4 bit weights of language models, and chooses the integers with second order information. That step is not used here, so the quality measured in this project says nothing about GPTQ.

### The offset

The offset `b` comes from [HQQ](https://mobiusml.github.io/hqq_blog/), by the solver that `torchao` 0.18.0 contains and with its settings. It starts at the minimum of the group, rounded to a whole number of steps `s`. Each of 20 rounds finds the integers for the current offset and the error `e = w - w_hat` of every weight. It leaves out the part

```
sign(e) * max(|e| - |e|^-0.3 / beta, 0)
```

of each error and adds the mean of what remains to the offset. `beta` is 10 in the first round and grows by 1 percent with each round. An error below about 0.15 has nothing left out in any round. A group with only such errors moves its offset until its errors add up to about zero.

The quantizer here runs all 20 rounds in float32, so the offset of a group does not depend on other groups. The code of `torchao` ends the rounds once the mean error of the whole matrix no longer falls, and on a CUDA card it computes in float16. In float16 it ended after 13 to 15 rounds on three of the pinned matrices, with other offsets in some groups. In float32 the early end never comes with the pinned weights. A few groups can still differ by up to about one and a half steps, because the first offset or a weight may lie halfway between two steps and round either way.

Until December 25, 2026 the offset was the minimum of the group. The [comparison of December 24](perplexity.md#the-rise-in-4-bits) is the reason for the change. In the same bytes that rule raised the perplexity of the model by 24.47 percent, and `torchao` with HQQ raised it by 17.65 percent. With the new offset the rise is [17.59 percent](perplexity.md#result). The kernels, the size of the format and the scale `s` are unchanged. A kernel does the same work whatever values it reads, so the kernel and decode times of December 24 were not taken again. The scores of the earlier rule stay in [their record](../results/perplexity-20261224.json), and [`compare_int4.py`](../scripts/compare_int4.py) can score that rule again as `int4 min max`.

## 8 bit weights: symmetric, one scale per output row

For row `i` of a weight matrix:

```
s_i = max_j |w_ij| / 127
q_ij = round(w_ij / s_i)      q in -127 .. 127
w_hat_ij = s_i * q_ij
```

A row of zeros takes `s_i = 0` and `q = 0`. Each weight takes one byte, and each row stores one `bfloat16` scale. Symmetric weight scales per channel are the scheme described by [Krishnamoorthi](https://doi.org/10.48550/arxiv.1806.08342) and by [Nagel et al.](https://doi.org/10.48550/arxiv.2106.08295).

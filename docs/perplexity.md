# Perplexity

Perplexity is the quality that this project sets beside each speed. It is the exponential of the mean negative natural logarithm of the probability that the model gives to each next token of the [evaluation text](choices.md#evaluation-text). A lower value means that the model predicts the text better. The script scores the model with each of the six paths of [model.md](model.md#timing-the-kernels) in its linear layers.

## Result

One run on December 25, 2026 scored 301,653 of the 301,948 tokens of the text with each path. The record is [perplexity-20261225.json](../results/perplexity-20261225.json).

| Path | Weights | Perplexity | Rise over 16 bits |
|---|---|---|---|
| `int4 CUDA` | `int4` | 10.7083 | 17.59 percent |
| `int4 Triton` | `int4` | 10.7097 | 17.61 percent |
| `int4 torch` | `int4` | 10.7064 | 17.57 percent |
| `int8 CUDA` | `int8` | 9.1263 | 0.22 percent |
| `int8 Triton` | `int8` | 9.1268 | 0.22 percent |
| `bf16 matmul` | `bf16` | 9.1064 |  |

The 8 bit weights raise the perplexity by 0.2 percent and the 4 bit weights by 17.6 percent. Paths that read the same format through different kernels differ by less than 0.04 percent, so the choice of the kernel has almost no part in the rise. What the paths of a format share is the quantizer and the stored weights. With the earlier rule for the offset of a group the 4 bit weights raised it by 24.5 percent. The [next section](#the-rise-in-4-bits) sets both rules beside other ways to fill the same storage. The rise in 8 bits has not been compared with another implementation. The formats of [choices.md](choices.md) round each weight to the nearest step, and the figures say nothing about methods that choose the integers with more information about the model, such as GPTQ.

## The rise in 4 bits

In 4 bits each group of 128 weights is stored as integers, a scale and an offset, and more than one rule can fill that storage. Until December 25, 2026 this project spanned a group from its minimum to its maximum. The scores of the six paths with that rule are in [perplexity-20261224.json](../results/perplexity-20261224.json). On December 24 [`compare_int4.py`](../scripts/compare_int4.py) scored the text with three other ways to fill the storage, and with the rule of minimum and maximum in float32. The record is [int4-comparison-20261224.json](../results/int4-comparison-20261224.json). Its result led to the [offset](choices.md#the-offset) that `int4 CUDA` has now.

| Weights | Perplexity | In 16 bits | Rise |
|---|---|---|---|
| `int4 CUDA` | 10.7083 | 9.1064 | 17.59 percent |
| `int4 min max` | 11.3350 | 9.1064 | 24.47 percent |
| `int4 float32 scale` | 11.2945 | 9.1064 | 24.03 percent |
| `int4 searched range` | 11.4702 | 9.1064 | 25.96 percent |
| `int4 torchao` | 11.2466 | 9.1074 | 23.49 percent |
| `int4 torchao HQQ` | 10.7150 | 9.1074 | 17.65 percent |

The column in 16 bits holds the score of the code that ran the row. The last two rows ran in the model of `transformers` 5.27.1, whose own score is `bf16 transformers` in the record, and the others in the decoder of this project.

| Weights | How the storage is filled |
|---|---|
| `int4 CUDA` | The quantizer of this project, from the table above. The scale spans the group, and the solver of HQQ finds the offset in float32 |
| `int4 min max` | The rule of minimum and maximum, scored as `int4 CUDA` on December 24 |
| `int4 float32 scale` | The rule of minimum and maximum with the scale and the offset in float32, which takes more bytes than the format |
| `int4 searched range` | The range with the least squared error in each group. Each end of the range can move inward by up to a quarter of its width, in steps of a fortieth. Range setting by squared error is described by [Nagel et al.](https://doi.org/10.48550/arxiv.2106.08295) |
| `int4 torchao` | [`torchao`](https://github.com/pytorch/ao) 0.18.0, which has the rule of minimum and maximum in its own code and computes it in `bfloat16` |
| `int4 torchao HQQ` | `torchao` with [HQQ](https://mobiusml.github.io/hqq_blog/), which keeps the scale of that rule and finds the offset in float16 |

The rise of 24.47 percent did not come from a fault in the quantizer. Another implementation of the rule of minimum and maximum raises the perplexity by 23.49 percent. The rounding of the scale and the offset to `bfloat16` had a small part, because the rise is still 24.03 percent without it.

The choice of the offset had a larger part. With the offset of HQQ the same bytes raise the perplexity by 17.59 percent in the quantizer of this project and by 17.65 percent in `torchao`. The rise of `int4 CUDA` is 28 percent smaller than that of `int4 min max`. This part of the loss belonged to the rule of minimum and maximum, because the storage is the same. How much of the rest another rule could remove is not known.

The squared error of the weights does not predict the score. The searched range has no larger squared error than the rule of minimum and maximum in any group, and its perplexity is higher.

The model may also be more sensitive to rounding than others. Its authors trained it on about 11 trillion tokens and call it overtrained ([Ben Allal et al.](https://doi.org/10.48550/arxiv.2502.02737)). [Kumar et al.](https://doi.org/10.48550/arxiv.2411.04330) found that the loss from rounding after training grows with the amount of training data, in models trained on up to 26 billion tokens. [Catalan-Tatjer et al.](https://doi.org/10.48550/arxiv.2510.06213) traced it to the learning rate together with other training settings. Neither explanation was tested here.

## What is scored

The rows of the `text` column of the test split are joined as they are, in order. A row with text ends in its own line break and an empty row adds nothing. The [tokenizer of the model](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) turns the whole into one sequence without added special tokens.

The sequence is cut into consecutive windows of 1,024 tokens. The last window may be shorter. Each window is read on its own, so a token is predicted from the tokens before it in the same window. The first token of a window has none and is not scored. A last window of one token is left out.

The 168 replaced layers run on the path that is scored. Everything else runs in the 16 bits of the checkpoint, the output layer included. The logarithms of the probabilities are taken in float32.

The positions of a window pass a kernel as one batch of up to 1,023 vectors. The [timed decode step](model.md#timing-a-decode-step) passes 1 to 16.

The two 8 bit paths read the same stored weights, and so do `int4 CUDA` and `int4 Triton`. Their scores can differ only by the rounding inside the kernels. `int4 torch` reads the same integers and scales. Its kernel expects the value of the integer 8 in place of the offset, and that value is rounded to `bfloat16` once more.

The value depends on the length of the window, on the joining of the rows and on the text. It is meant for comparing the paths of this project with each other and with other code that is scored on the same windows. A perplexity published elsewhere for the same split may follow other rules.

## Run

The first command downloads the model, about 3.4 GB, and the text at the revisions in [choices.md](choices.md). It checks each file against its SHA-256 and keeps a file that is already there and passes. A file that differs stops the script and stays as it is.

```
python scripts/fetch_sources.py <model folder> <text folder>
python scripts/measure_perplexity.py <model folder> <text folder> <results file>
```

The second command scores the six paths one after the other. `--path "int4 CUDA"` limits it to that path and can be given more than once. It needs the CUDA card and the [built kernels](kernels.md#build), also for the 16 bit path alone. It refuses a tree with uncommitted changes, a model or a text that is not the pinned one and a results file that already exists. The results file names the commit, the versions of torch, CUDA and `triton-windows`, the SHA-256 of each input file and the state of the card before the run. For each path it gives the name, the weight format, the number of scored tokens, the sum of the negative logarithms and the perplexity.

The comparison of the 4 bit weights takes the same three arguments and needs the packages of the `compare` extra.

```
pip install -e ".[compare]"
python scripts/compare_int4.py <model folder> <text folder> <results file>
```

## What the tests cover

The tests in [`tests/test_perplexity.py`](../tests/test_perplexity.py) need no network, and all but one run on the CPU. They use a random model with three layers. On random sequences of 40, 41 and 45 tokens the score equals the loss that `transformers` 5.27.1 computes for each window. A run of the script reads a text of five tokens with a tokenizer of 300 words and scores it on stand ins for three of the paths. One keeps the weights as they are, and two compute the float32 product with the stored weights of the 8 bit and the 4 bit format. Each score equals the loss of `transformers` with the same weights in the replaced layers. The logarithms of 16 bit scores are taken in float32. A changed tree or a file with another SHA-256 is refused, and a download that does not match leaves no file. The test that needs the card runs the script on the six real paths and compares each score with a separate run of the same path.

The tests in [`tests/test_compare_int4.py`](../tests/test_compare_int4.py) check that the searched range has no larger squared error than the rule of minimum and maximum in any group. With `torchao` installed they compare the offsets of the quantizer with those that the solver of `torchao` finds in float32. On the card they check that `torchao` quantizes the layers that the decoder replaces and no others, and that under the same rule more than 95 percent of its weights lie within a tenth of a step of those of this project. For HQQ the test has `torchao` run its solver in float32, because in float16 it moves the offset of about 5 percent of the groups by more than a tenth of a step. The tests that use `torchao` are skipped without it.

A test in [`tests/test_records.py`](../tests/test_records.py) computes each perplexity of the three records again from its sum and compares the tables of scores on this page with the records.

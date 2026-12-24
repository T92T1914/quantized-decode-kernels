# Perplexity

Perplexity is the quality that this project sets beside each speed. It is the exponential of the mean negative natural logarithm of the probability that the model gives to each next token of the [evaluation text](choices.md#evaluation-text). A lower value means that the model predicts the text better. The script scores the model with each of the six paths of [model.md](model.md#timing-the-kernels) in its linear layers.

## Result

One run on December 24, 2026 scored 301,653 of the 301,948 tokens of the text with each path. The record is [perplexity-20261224.json](../results/perplexity-20261224.json).

| Path | Weights | Perplexity | Rise over 16 bits |
|---|---|---|---|
| `int4 CUDA` | `int4` | 11.3350 | 24.47 percent |
| `int4 Triton` | `int4` | 11.3354 | 24.48 percent |
| `int4 torch` | `int4` | 11.3347 | 24.47 percent |
| `int8 CUDA` | `int8` | 9.1263 | 0.22 percent |
| `int8 Triton` | `int8` | 9.1268 | 0.22 percent |
| `bf16 matmul` | `bf16` | 9.1064 |  |

The 8 bit weights raise the perplexity by 0.2 percent and the 4 bit weights by 24.5 percent. Paths that read the same format through different kernels differ by less than 0.01 percent, so the choice of the kernel has almost no part in the rise. What the paths of a format share is the quantizer and the stored weights. The size of the rise has not been compared with another implementation of the two formats. The formats of [choices.md](choices.md) round each weight to the nearest step, and the figures say nothing about methods that choose the integers in another way, such as GPTQ.

## What is scored

The rows of the `text` column of the test split are joined as they are, in order. A row with text ends in its own line break and an empty row adds nothing. The [tokenizer of the model](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) turns the whole into one sequence without added special tokens.

The sequence is cut into consecutive windows of 1,024 tokens. The last window may be shorter. Each window is read on its own, so a token is predicted from the tokens before it in the same window. The first token of a window has none and is not scored. A last window of one token is left out.

The 168 replaced layers run on the path that is scored. Everything else runs in the 16 bits of the checkpoint, the output layer included. The logarithms of the probabilities are taken in float32.

The positions of a window pass a kernel as one batch of up to 1,023 vectors. The [timed decode step](model.md#timing-a-decode-step) passes 1 to 16.

The two 8 bit paths read the same stored weights, and so do `int4 CUDA` and `int4 Triton`. Their scores can differ only by the rounding inside the kernels. `int4 torch` reads the same integers and scales. Its kernel expects the value of the integer 8 in place of the offset, and that value is rounded to `bfloat16` once more.

The value depends on the length of the window, on the joining of the rows and on the text. It is meant for comparing the paths of this project with each other. A perplexity published elsewhere for the same split may follow other rules.

## Run

The first command downloads the model, about 3.4 GB, and the text at the revisions in [choices.md](choices.md). It checks each file against its SHA-256 and keeps a file that is already there and passes. A file that differs stops the script and stays as it is.

```
python scripts/fetch_sources.py <model folder> <text folder>
python scripts/measure_perplexity.py <model folder> <text folder> <results file>
```

The second command scores the six paths one after the other. `--path "int4 CUDA"` limits it to that path and can be given more than once. It needs the CUDA card and the [built kernels](kernels.md#build), also for the 16 bit path alone. It refuses a tree with uncommitted changes, a model or a text that is not the pinned one and a results file that already exists. The results file names the commit, the versions of torch, CUDA and `triton-windows`, the SHA-256 of each input file and the state of the card before the run. For each path it gives the name, the weight format, the number of scored tokens, the sum of the negative logarithms and the perplexity.

## What the tests cover

The tests in [`tests/test_perplexity.py`](../tests/test_perplexity.py) need no network, and all but one run on the CPU. They use a random model with three layers. On random sequences of 40, 41 and 45 tokens the score equals the loss that `transformers` 5.27.1 computes for each window. A run of the script reads a text of five tokens with a tokenizer of 300 words and scores it on stand ins for three of the paths. One keeps the weights as they are, and two compute the float32 product with the stored weights of the 8 bit and the 4 bit format. Each score equals the loss of `transformers` with the same weights in the replaced layers. The logarithms of 16 bit scores are taken in float32. A changed tree or a file with another SHA-256 is refused, and a download that does not match leaves no file. The test that needs the card runs the script on the six real paths and compares each score with a separate run of the same path.

A test in [`tests/test_records.py`](../tests/test_records.py) computes each perplexity of the record again from its sum and compares the table on this page with the record.

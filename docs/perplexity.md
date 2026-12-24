# Perplexity

Perplexity is the quality that this project sets beside each speed. It is the exponential of the mean negative natural logarithm of the probability that the model gives to each next token of the [evaluation text](choices.md#evaluation-text). A lower value means that the model predicts the text better. The script measures the 16 bit model. No value has been recorded.

## What is scored

The rows of the `text` column of the test split are joined as they are, in order. A row with text ends in its own line break and an empty row adds nothing. The [tokenizer of the model](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/tree/effd688a12921b4cc83e3312b6feb579f70f9c71) turns the whole into one sequence without added special tokens.

The sequence is cut into consecutive windows of 1,024 tokens. The last window may be shorter. Each window is read on its own, so a token is predicted from the tokens before it in the same window. The first token of a window has none and is not scored. A last window of one token is left out.

The layers run in the 16 bits of the checkpoint, the output layer included. The logarithms of the probabilities are taken in float32.

The value depends on the length of the window, on the joining of the rows and on the text. It is meant for comparing the paths of this project with each other. A perplexity published elsewhere for the same split may follow other rules.

## Run

The first command downloads the model, about 3.4 GB, and the text at the revisions in [choices.md](choices.md). It checks each file against its SHA-256 and keeps a file that is already there and passes. A file that differs stops the script and stays as it is.

```
python scripts/fetch_sources.py <model folder> <text folder>
python scripts/measure_perplexity.py <model folder> <text folder> <results file>
```

The second command needs the CUDA card and the [built kernels](kernels.md#build), because it takes the 16 bit path from the list that also holds the kernels. It refuses a tree with uncommitted changes, a model or a text that is not the pinned one and a results file that already exists. The results file names the commit, the versions of torch and CUDA, the SHA-256 of each input file and the state of the card before the run.

## What the tests cover

The tests in [`tests/test_perplexity.py`](../tests/test_perplexity.py) run on the CPU without a network. They use a random model with three layers. On random sequences of 40, 41 and 45 tokens the score equals the loss that `transformers` 5.27.1 computes for each window. A run of the script reads a text of five tokens with a tokenizer of 300 words. The logarithms of 16 bit scores are taken in float32. A changed tree or a file with another SHA-256 is refused, and a download that does not match leaves no file.

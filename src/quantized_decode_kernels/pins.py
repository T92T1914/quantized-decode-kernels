"""The files of the model and of the text at the revisions in docs/choices.md, with their SHA-256."""

import hashlib

MODEL_REPOSITORY = "HuggingFaceTB/SmolLM2-1.7B"
MODEL_REVISION = "effd688a12921b4cc83e3312b6feb579f70f9c71"
# The two files that define the model, and the one that turns text into its tokens.
MODEL = {
    "config.json": "33397f6af8090f7290f27ce6fb1cd23a95fd0915a5c648dfd10b6002aaf7fc48",
    "model.safetensors": "1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0",
}
TOKENIZER = {
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}

TEXT_REPOSITORY = "datasets/Salesforce/wikitext"
TEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
TEXT_FILE = "test-00000-of-00001.parquet"
TEXT_FOLDER = "wikitext-2-raw-v1"
TEXT = {TEXT_FILE: "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"}


def sha256_of(path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def refuse_other_files(folder, files):
    """Stop unless every file of `files` in `folder` has the SHA-256 named for it."""
    for name, expected in files.items():
        if sha256_of(folder / name) != expected:
            raise SystemExit(f"{name} is not the file at the revision in docs/choices.md")

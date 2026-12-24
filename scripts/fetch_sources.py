"""Download the model and the evaluation text at the revisions in docs/choices.md.

Every file is checked against its SHA-256. A file that is already there and passes is kept.
"""

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantized_decode_kernels import pins  # noqa: E402


def downloads(model_folder, text_folder):
    """Every file as (address, where it goes, its SHA-256)."""
    base = "https://huggingface.co"
    model = f"{base}/{pins.MODEL_REPOSITORY}/resolve/{pins.MODEL_REVISION}"
    text = f"{base}/{pins.TEXT_REPOSITORY}/resolve/{pins.TEXT_REVISION}/{pins.TEXT_FOLDER}"
    for name, sha256 in (pins.MODEL | pins.TOKENIZER).items():
        yield f"{model}/{name}", model_folder / name, sha256
    for name, sha256 in pins.TEXT.items():
        yield f"{text}/{name}", text_folder / name, sha256


def fetch(address, target, sha256):
    """Put the file at `target`. A download that fails or differs leaves nothing there."""
    if target.exists():
        if pins.sha256_of(target) != sha256:
            raise SystemExit(f"{target} exists and is not the pinned file. It was left as it is")
        print(f"kept {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(address, timeout=60) as response, open(part, "wb") as file:
            shutil.copyfileobj(response, file, 1 << 20)
        if pins.sha256_of(part) != sha256:
            raise SystemExit(f"the download of {address} does not have the pinned SHA-256")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    print(f"downloaded {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="folder for the model, about 3.4 GB")
    parser.add_argument("text", type=Path, help="folder for the evaluation text")
    arguments = parser.parse_args()
    for address, target, sha256 in downloads(arguments.model, arguments.text):
        fetch(address, target, sha256)


if __name__ == "__main__":
    main()

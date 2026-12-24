"""The hash that ties a built CUDA library to the sources in csrc."""

import hashlib
from pathlib import Path

CSRC = Path(__file__).resolve().parents[2] / "csrc"


def sources_hash(folder: Path = CSRC) -> str:
    """The same for Windows and Unix line ends, because Git may check out either."""
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        text = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{path.name} {len(text)}\n".encode() + text)
    return digest.hexdigest()

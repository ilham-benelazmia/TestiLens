"""Download the reranker used by scripts/ask.py (about 590 MB, once).

    pip install onnxruntime "tokenizers>=1.0"
    python scripts/download_reranker.py

The files go to data/models/bge-reranker-v2-m3, which is ignored by Git. They come from
Hugging Face, always in the same version, and are checked after the download.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.retrieval.reranker import DEFAULT_RERANKER_DIR, MODEL_FILE, TOKENIZER_FILE

BASE = (
    "https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/resolve/"
    "6f5ff65298512715a1e669753bc754d2bc8f367b/"
)
FILES = {
    TOKENIZER_FILE: ("tokenizer.json", "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3"),
    MODEL_FILE: ("onnx/model_int8.onnx", "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d"),
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    """Write to a temporary file first: an interrupted download is never used."""

    partial = target.with_name(target.name + ".tmp")

    with urlopen(url, timeout=60) as response, partial.open("wb") as file:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0

        while block := response.read(1 << 20):
            file.write(block)
            done += len(block)
            if total:
                print(f"\r  {target.name}: {100 * done // total} %", end="", flush=True)

    print()

    if sha256(partial) != expected:
        partial.unlink()
        raise ValueError(f"{target.name} is incomplete or different. Run the script again.")

    partial.replace(target)


def main() -> int:
    DEFAULT_RERANKER_DIR.mkdir(parents=True, exist_ok=True)

    try:
        for name, (remote, expected) in FILES.items():
            target = DEFAULT_RERANKER_DIR / name

            if target.is_file() and sha256(target) == expected:
                print(f"  {name}: already there")
            else:
                download(BASE + remote, target, expected)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"The reranker is ready in {DEFAULT_RERANKER_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

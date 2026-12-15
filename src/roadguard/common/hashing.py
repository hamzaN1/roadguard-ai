"""File hashing helpers used for integrity checks and duplicate detection."""

from __future__ import annotations

import hashlib
from pathlib import Path

_CHUNK = 8 * 1024 * 1024


def file_digest(path: str | Path, algorithm: str = "sha256", chunk_size: int = _CHUNK) -> str:
    """Return the hex digest of a file, streaming it in chunks."""
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: str | Path) -> str:
    return file_digest(path, "sha256")


def md5_file(path: str | Path) -> str:
    # MD5 is used only to match the checksum published by the data provider, not for security.
    return file_digest(path, "md5")

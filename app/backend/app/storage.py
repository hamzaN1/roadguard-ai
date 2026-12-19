"""Upload validation and content-addressed storage.

The client's filename is never used to build a path: files are stored as
``<upload_dir>/<sha256[:2]>/<sha256>.<ext>`` after Pillow has verified the content.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG": ("image/jpeg", ".jpg"), "PNG": ("image/png", ".png")}
_CHUNK = 1 << 20


class UploadError(ValueError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedImage:
    data: bytes
    sha256: str
    content_type: str
    extension: str
    width: int
    height: int


async def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    buffer = bytearray()
    while chunk := await upload.read(_CHUNK):
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise UploadError(413, f"File exceeds the {max_bytes // (1024 * 1024)} MB limit")
    if not buffer:
        raise UploadError(422, "Empty file")
    return bytes(buffer)


def validate_image(data: bytes, max_side: int) -> ValidatedImage:
    try:
        with PILImage.open(io.BytesIO(data)) as probe:
            fmt = probe.format or ""
            probe.verify()
        with PILImage.open(io.BytesIO(data)) as img:
            width, height = img.size
            img.load()  # decode fully: truncated files fail here
    except PILImage.DecompressionBombError as exc:
        raise UploadError(422, "Image dimensions are too large") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UploadError(415, "Not a valid JPEG or PNG image") from exc
    if fmt not in ALLOWED_FORMATS:
        raise UploadError(415, f"Unsupported image format {fmt or 'unknown'}; use JPEG or PNG")
    if max(width, height) > max_side:
        raise UploadError(422, f"Image side exceeds {max_side} px")
    content_type, extension = ALLOWED_FORMATS[fmt]
    return ValidatedImage(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        content_type=content_type,
        extension=extension,
        width=width,
        height=height,
    )


def storage_key(image: ValidatedImage) -> str:
    return f"{image.sha256[:2]}/{image.sha256}{image.extension}"


def store(image: ValidatedImage, upload_dir: Path) -> str:
    key = storage_key(image)
    target = upload_dir / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
        with os.fdopen(fd, "wb") as handle:
            handle.write(image.data)
        os.replace(tmp, target)
    return key


def resolve(upload_dir: Path, key: str) -> Path:
    """Path for a stored key, refusing anything that escapes the upload directory."""
    root = upload_dir.resolve()
    path = (root / key).resolve()
    if root not in path.parents:
        raise UploadError(404, "Not found")
    return path

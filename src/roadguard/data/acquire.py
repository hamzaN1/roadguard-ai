"""Download the dataset archive from its official source, verify it, and extract it safely."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

from roadguard.common.hashing import md5_file


class IntegrityError(RuntimeError):
    """The downloaded file does not match the published size/checksum."""


def verify_file(path: Path, expected_md5: str | None, expected_size: int | None) -> None:
    if not path.is_file():
        raise IntegrityError(f"{path} does not exist")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise IntegrityError(f"{path}: size {path.stat().st_size} != expected {expected_size}")
    if expected_md5 is not None:
        actual = md5_file(path)
        if actual != expected_md5.lower():
            raise IntegrityError(f"{path}: md5 {actual} != expected {expected_md5}")


def download_file(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    expected_size: int | None = None,
    progress: bool = True,
    timeout: float = 60.0,
) -> Path:
    """Stream ``url`` to ``dest`` (via a ``.part`` file) and verify it.

    An existing ``dest`` that already verifies is reused without re-downloading.
    """
    if dest.exists():
        try:
            verify_file(dest, expected_md5, expected_size)
            return dest
        except IntegrityError:
            dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "roadguard-data-fetch/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0) or expected_size
        with tqdm(total=total, unit="B", unit_scale=True, disable=not progress) as bar:
            while chunk := response.read(8 * 1024 * 1024):
                out.write(chunk)
                bar.update(len(chunk))
    verify_file(part, expected_md5, expected_size)
    part.replace(dest)
    return dest


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a zip, refusing any member that would escape ``dest_dir`` (zip-slip)."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            target = (dest_root / member.filename).resolve()
            if dest_root != target and dest_root not in target.parents:
                raise IntegrityError(f"Unsafe path in archive: {member.filename!r}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted

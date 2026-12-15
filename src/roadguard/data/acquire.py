"""Download the dataset archive from its official source, verify it, and extract it safely."""

from __future__ import annotations

import io
import shutil
import struct
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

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


MemberFilter = Callable[[str], bool]


def _keep_all(_name: str) -> bool:
    return True


def _extract_one(
    archive: zipfile.ZipFile, member: zipfile.ZipInfo, dest_root: Path, keep: MemberFilter
) -> Path | None:
    """Extract one member into ``dest_root``, refusing paths that escape it (zip-slip)."""
    target = (dest_root / member.filename).resolve()
    if dest_root != target and dest_root not in target.parents:
        raise IntegrityError(f"Unsafe path in archive: {member.filename!r}")
    if member.is_dir() or not keep(member.filename):
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


def _extract_members(
    archive: zipfile.ZipFile, dest_root: Path, keep: MemberFilter = _keep_all
) -> list[Path]:
    extracted: list[Path] = []
    for member in archive.infolist():
        target = _extract_one(archive, member, dest_root, keep)
        if target is not None:
            extracted.append(target)
    return extracted


def safe_extract_zip(zip_path: Path, dest_dir: Path, keep: MemberFilter = _keep_all) -> list[Path]:
    """Extract a zip, refusing any member that would escape ``dest_dir`` (zip-slip)."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        return _extract_members(archive, dest_root, keep)


class _FileWindow(io.RawIOBase):
    """Read-only, seekable view of bytes ``[start, start + length)`` of an open file.

    Lets a zip stored *uncompressed* inside another zip be opened in place, without copying
    the inner archive (10.6 GB for RDD2022's Norway subset) to disk first.
    """

    def __init__(self, handle: BinaryIO, start: int, length: int) -> None:
        self._h, self._start, self._len, self._pos = handle, start, length, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._len}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer: Any) -> int:
        size = max(0, min(len(buffer), self._len - self._pos))
        if size == 0:
            return 0
        self._h.seek(self._start + self._pos)
        data = self._h.read(size)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


def _stored_member_offset(handle: BinaryIO, info: zipfile.ZipInfo) -> int:
    """Byte offset of a member's data (after its local file header)."""
    handle.seek(info.header_offset)
    header = handle.read(30)
    if header[:4] != b"PK\x03\x04":
        raise IntegrityError(f"Bad local header for {info.filename!r}")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return int(info.header_offset) + 30 + int(name_len) + int(extra_len)


def extract_nested_archive(
    archive_path: Path, dest_dir: Path, keep: MemberFilter = _keep_all
) -> list[Path]:
    """Extract an archive whose members may themselves be zip files (RDD2022 layout:
    ``RDD2022/<Subset>.zip`` -> ``<Subset>/{train,test}/...``).

    Inner zips are extracted into the folder that contained them. ``keep`` receives each
    inner member name (e.g. ``Japan/test/images/x.jpg``) and can skip unneeded files.
    Stored (uncompressed) inner zips are read in place; compressed ones via a temp file.
    """
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with archive_path.open("rb") as handle, zipfile.ZipFile(handle) as outer:
        for info in outer.infolist():
            if info.is_dir():
                continue
            if not info.filename.lower().endswith(".zip"):
                target = _extract_one(outer, info, dest_root, keep)
                if target is not None:
                    extracted.append(target)
                continue
            inner_root = (dest_root / info.filename).resolve().parent
            if dest_root != inner_root and dest_root not in inner_root.parents:
                raise IntegrityError(f"Unsafe path in archive: {info.filename!r}")
            if info.compress_type == zipfile.ZIP_STORED:
                window = _FileWindow(handle, _stored_member_offset(handle, info), info.file_size)
                with zipfile.ZipFile(window) as inner:
                    extracted += _extract_members(inner, inner_root, keep)
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_zip = Path(tmp) / "inner.zip"
                    with outer.open(info) as src, tmp_zip.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted += safe_extract_zip(tmp_zip, inner_root, keep)
    return extracted


def skip_unlabelled_test(name: str) -> bool:
    """Member filter: drop official ``test/`` images (unlabelled and unused here)."""
    return "/test/" not in f"/{name}"

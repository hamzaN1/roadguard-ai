from __future__ import annotations

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

from roadguard.common.env_info import collect_env_info
from roadguard.data.acquire import (
    IntegrityError,
    download_file,
    extract_nested_archive,
    safe_extract_zip,
    skip_unlabelled_test,
    verify_file,
)
from roadguard.data.filelist import parse_file_list, summarize_file_list
from tests.conftest import REPO_ROOT

TREE = """Folder PATH listing for volume Windows
Volume serial number is 0000-0000
C:.
|   Directory_Structure_CRDDC_RDD2022.txt
|
+---Japan
|   +---test
|   |   \\---images
|   |           Japan_000002.jpg
|   \\---train
|       +---annotations
|       |   \\---xmls
|       |           Japan_000000.xml
|       |           Japan_000001.xml
|       |           Japan_000005.xml
|       \\---images
|               Japan_000000.jpg
|               Japan_000001.jpg
|               Japan_000003.jpg
\\---Norway
    \\---train
        +---annotations
        |   \\---xmls
        |           Norway_000000.xml
        \\---images
                Norway_000000.jpg
"""


def test_parse_file_list_and_summary() -> None:
    files = parse_file_list(TREE)
    assert {(f.subset, f.split, f.kind) for f in files} == {
        ("Japan", "test", "images"),
        ("Japan", "train", "xmls"),
        ("Japan", "train", "images"),
        ("Norway", "train", "xmls"),
        ("Norway", "train", "images"),
    }
    summary = summarize_file_list(files).set_index("subset")
    japan = summary.loc["Japan"]
    assert japan["train_images"] == 3 and japan["train_xmls"] == 3
    assert japan["train_images_without_xml"] == 1  # Japan_000003
    assert japan["train_xmls_without_image"] == 1  # Japan_000005
    assert japan["test_images_unlabelled"] == 1
    assert japan["train_index_gaps"] == 1  # 0,1,3
    assert summary.loc["Norway", "test_images_unlabelled"] == 0


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def test_verify_file(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"roadguard")
    verify_file(p, _md5(b"roadguard"), 9)
    with pytest.raises(IntegrityError, match="size"):
        verify_file(p, None, 10)
    with pytest.raises(IntegrityError, match="md5"):
        verify_file(p, _md5(b"other"), None)
    with pytest.raises(IntegrityError, match="does not exist"):
        verify_file(tmp_path / "missing", None, None)


def test_download_file_verifies_and_reuses(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 1000)
    dest = tmp_path / "out" / "archive.bin"
    download_file(
        src.as_uri(), dest, expected_md5=_md5(b"x" * 1000), expected_size=1000, progress=False
    )
    assert dest.read_bytes() == b"x" * 1000
    src.unlink()  # a verified existing file must not be re-downloaded
    download_file("file:///nonexistent", dest, expected_md5=_md5(b"x" * 1000), progress=False)


def test_download_file_rejects_bad_checksum(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"data")
    dest = tmp_path / "archive.bin"
    with pytest.raises(IntegrityError):
        download_file(src.as_uri(), dest, expected_md5=_md5(b"different"), progress=False)
    assert not dest.exists()


def test_safe_extract_zip(tmp_path: Path) -> None:
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("RDD2022/Japan/train/images/a.jpg", b"img")
    out = safe_extract_zip(good, tmp_path / "x")
    assert out[0].read_bytes() == b"img"

    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../../escape.txt", b"bad")
    with pytest.raises(IntegrityError, match="Unsafe path"):
        safe_extract_zip(evil, tmp_path / "y")
    assert not (tmp_path / "escape.txt").exists()


def test_env_info_is_json_serialisable() -> None:
    info = collect_env_info(REPO_ROOT, include_torch=False)
    json.dumps(info)
    assert info["python"]
    assert {"numpy", "ultralytics", "torch"} <= set(info["packages"])
    assert "commit" in info["git"]


def test_gitignore_blocks_data_and_secrets() -> None:
    probe = [
        "data/RDD2022/x.jpg",
        "artifacts/run/best.pt",
        ".env",
        "mlruns/0/meta.yaml",
        "runs/detect/train/weights/last.pt",
        "some/dir/image.png",
        "RDD2022.zip",
        "reports/dataset_audit/samples/a.jpg",
    ]
    try:
        result = subprocess.run(
            ["git", "check-ignore", *probe],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except OSError:
        pytest.skip("git not available")
    if result.returncode == 128:
        pytest.skip("not a git repository")
    ignored = set(result.stdout.split())
    assert ignored == set(probe)
    kept = subprocess.run(
        [
            "git",
            "check-ignore",
            ".env.example",
            "configs/dataset.yaml",
            "data_splits/rdd2022/manifest.csv",
            "src/roadguard/data/voc.py",
            "notebooks/01_dataset_audit.ipynb",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert kept.stdout.strip() == ""


def _inner_zip(members: dict[str, bytes], compression: int) -> bytes:
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _rdd_like_archive(path: Path, inner_compression: int = zipfile.ZIP_STORED) -> None:
    """Mimic the verified RDD2022 layout: RDD2022/<Subset>.zip (stored) -> <Subset>/..."""
    japan = _inner_zip(
        {
            "Japan/train/images/Japan_000000.jpg": b"img0",
            "Japan/train/annotations/xmls/Japan_000000.xml": b"<annotation/>",
            "Japan/test/images/Japan_000001.jpg": b"test-img",
        },
        zipfile.ZIP_DEFLATED,
    )
    norway = _inner_zip(
        {"Norway/train/images/Norway_000000.jpg": b"n" * 5000}, zipfile.ZIP_DEFLATED
    )
    with zipfile.ZipFile(path, "w") as outer:
        outer.writestr(zipfile.ZipInfo("RDD2022/Japan.zip"), japan, compress_type=inner_compression)
        outer.writestr(
            zipfile.ZipInfo("RDD2022/Norway.zip"), norway, compress_type=inner_compression
        )
        outer.writestr("RDD2022/README.txt", b"readme")


@pytest.mark.parametrize("inner_compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_extract_nested_archive_layout(tmp_path: Path, inner_compression: int) -> None:
    archive = tmp_path / "rdd.zip"
    _rdd_like_archive(archive, inner_compression)
    dest = tmp_path / "data"
    files = extract_nested_archive(archive, dest)
    root = dest / "RDD2022"
    assert (root / "Japan/train/images/Japan_000000.jpg").read_bytes() == b"img0"
    assert (root / "Japan/train/annotations/xmls/Japan_000000.xml").is_file()
    assert (root / "Norway/train/images/Norway_000000.jpg").read_bytes() == b"n" * 5000
    assert (root / "Japan/test/images/Japan_000001.jpg").is_file()
    assert (root / "README.txt").is_file()
    assert not (root / "Japan.zip").exists()  # inner zips are not left on disk
    assert len(files) == 5


def test_extract_nested_archive_skips_unlabelled_test(tmp_path: Path) -> None:
    archive = tmp_path / "rdd.zip"
    _rdd_like_archive(archive)
    extract_nested_archive(archive, tmp_path / "data", skip_unlabelled_test)
    root = tmp_path / "data" / "RDD2022"
    assert (root / "Japan/train/images/Japan_000000.jpg").is_file()
    assert not (root / "Japan/test").exists()


def test_extract_nested_archive_rejects_slip_in_inner_zip(tmp_path: Path) -> None:
    evil_inner = _inner_zip({"../../../escape.txt": b"bad"}, zipfile.ZIP_DEFLATED)
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as outer:
        outer.writestr(zipfile.ZipInfo("RDD2022/Evil.zip"), evil_inner)
    with pytest.raises(IntegrityError, match="Unsafe path"):
        extract_nested_archive(archive, tmp_path / "data")
    assert not (tmp_path / "escape.txt").exists()


def test_extracted_layout_is_discoverable(tmp_path: Path) -> None:
    """The extracted tree must be found by the same discovery code the pipeline uses."""
    from roadguard.common.config import load_dataset_config
    from roadguard.data.records import discover_records, find_dataset_root

    archive = tmp_path / "rdd.zip"
    _rdd_like_archive(archive)
    extract_nested_archive(archive, tmp_path / "data", skip_unlabelled_test)
    cfg = load_dataset_config(REPO_ROOT / "configs" / "dataset.yaml")
    root = find_dataset_root(tmp_path / "data", cfg.layout, ["Japan", "Norway"])
    found = discover_records(root, ["Japan", "Norway"], cfg.layout)
    assert sorted(r.image_id for r in found.records) == ["Japan_000000", "Norway_000000"]
    assert found.records[0].xml_path is not None

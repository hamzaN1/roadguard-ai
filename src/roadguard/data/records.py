"""Discovery of image/annotation pairs in an extracted RDD2022-style directory tree."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from roadguard.common.config import LayoutConfig

_TRAILING_DIGITS = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class ImageRecord:
    image_id: str
    subset: str
    image_path: Path
    xml_path: Path | None

    @property
    def sequence_index(self) -> int | None:
        return sequence_index(self.image_id)


@dataclass(frozen=True)
class Discovery:
    records: tuple[ImageRecord, ...]
    orphan_xmls: tuple[Path, ...]
    missing_subsets: tuple[str, ...]


def sequence_index(image_id: str) -> int | None:
    """Trailing integer of an image id (``Japan_000123`` -> ``123``), if any."""
    match = _TRAILING_DIGITS.search(image_id)
    return int(match.group(1)) if match else None


def find_dataset_root(base: Path, layout: LayoutConfig, subsets: Iterable[str]) -> Path:
    """Locate the folder that directly contains the subset folders.

    Accepts ``base`` itself, ``base/<root_dirname>``, or a single nested folder, because the
    archive's top-level folder name is not guaranteed.
    """
    wanted = list(subsets)

    def _has_subsets(path: Path) -> bool:
        return any((path / s).is_dir() for s in wanted)

    candidates = [base, base / layout.root_dirname]
    if base.is_dir():
        candidates += sorted(p for p in base.iterdir() if p.is_dir())
    for candidate in candidates:
        if candidate.is_dir() and _has_subsets(candidate):
            return candidate
    raise FileNotFoundError(
        f"No dataset root containing any of {wanted} found under {base}. "
        "Check paths.data_root and layout.root_dirname."
    )


def discover_records(dataset_root: Path, subsets: Iterable[str], layout: LayoutConfig) -> Discovery:
    """Pair every image with its XML annotation (by file stem) for the given subsets."""
    records: list[ImageRecord] = []
    orphans: list[Path] = []
    missing: list[str] = []
    seen_ids: dict[str, Path] = {}
    ext = layout.image_extension.lower()

    for subset in subsets:
        image_dir = dataset_root / subset / layout.images_subdir
        xml_dir = dataset_root / subset / layout.annotations_subdir
        if not image_dir.is_dir():
            missing.append(subset)
            continue
        xmls = {p.stem: p for p in xml_dir.glob("*.xml")} if xml_dir.is_dir() else {}
        images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() == ext)
        image_stems = set()
        for image_path in images:
            stem = image_path.stem
            if stem in seen_ids:
                raise ValueError(f"Duplicate image id {stem!r}: {seen_ids[stem]} and {image_path}")
            seen_ids[stem] = image_path
            image_stems.add(stem)
            records.append(ImageRecord(stem, subset, image_path, xmls.get(stem)))
        orphans.extend(path for stem, path in sorted(xmls.items()) if stem not in image_stems)

    return Discovery(tuple(records), tuple(orphans), tuple(missing))

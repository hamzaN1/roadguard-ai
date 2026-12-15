"""Shared fixtures: a tiny synthetic RDD2022-style dataset generated at test time.

No real dataset imagery is stored in the repository. The synthetic tree deliberately contains
the edge cases the pipeline must handle: an extra (non-kept) label, a background image, an
out-of-bounds box, numbering gaps, an exact duplicate and a near duplicate.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from roadguard.common.config import DatasetConfig, PathsConfig, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
W, H = 64, 48


def write_image(path: Path, seed: int, brighten: int = 0) -> None:
    rng = np.random.default_rng(seed)
    # Smooth random blobs (not pure noise) so pHash behaves like it does on photos.
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    if brighten:
        img = np.clip(img.astype(np.int16) + brighten, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    buf.tofile(str(path))


def write_xml(
    path: Path,
    filename: str,
    objects: list[tuple[str, float, float, float, float]],
    size: tuple[int, int] | None = (W, H),
) -> None:
    objs = "".join(
        f"<object><name>{label}</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>"
        f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"
        for label, x0, y0, x1, y1 in objects
    )
    size_xml = (
        f"<size><width>{size[0]}</width><height>{size[1]}</height><depth>3</depth></size>"
        if size
        else ""
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"<annotation><filename>{filename}</filename>{size_xml}{objs}</annotation>",
        encoding="utf-8",
    )


LABELS = ["D00", "D10", "D20", "D40"]


@dataclass(frozen=True)
class MiniDataset:
    data_root: Path
    dataset_root: Path


@pytest.fixture
def mini_dataset(tmp_path: Path) -> MiniDataset:
    root = tmp_path / "data" / "RDD2022"
    plan: dict[str, list[int]] = {
        "Japan": list(range(20)),
        "India": [0, 1, 2, 5, 6, 7, 10, 11, 12, 13],
        "China_Drone": [0, 1, 2, 3],
    }
    seed = 0
    for subset, indices in plan.items():
        for idx in indices:
            stem = f"{subset}_{idx:06d}"
            img = root / subset / "train" / "images" / f"{stem}.jpg"
            xml = root / subset / "train" / "annotations" / "xmls" / f"{stem}.xml"
            seed += 1
            write_image(img, seed)
            label = LABELS[idx % 4]
            objects: list[tuple[str, float, float, float, float]] = [(label, 5, 5, 30, 25)]
            if stem == "Japan_000003":
                objects.append(("D43", 10, 10, 20, 20))  # extra label to be dropped
            if stem == "Japan_000004":
                objects = []  # background image
            if stem == "India_000005":
                objects.append(("D40", 50, 30, 70, 50))  # extends beyond 64x48
            write_xml(xml, f"{stem}.jpg", objects)
    # Exact duplicate: Japan_000019 has identical bytes to Japan_000000.
    shutil.copyfile(
        root / "Japan/train/images/Japan_000000.jpg", root / "Japan/train/images/Japan_000019.jpg"
    )
    # Near duplicate: India_000013 is a slightly brightened India_000001.
    src_seed = 20 + 2  # India_000001 was the 22nd image written (seeds start at 1)
    write_image(root / "India/train/images/India_000013.jpg", src_seed, brighten=4)
    return MiniDataset(data_root=tmp_path / "data", dataset_root=root)


def dataset_config_dict(**split_overrides: Any) -> dict[str, Any]:
    raw = load_yaml(REPO_ROOT / "configs" / "dataset.yaml")
    raw["subsets"] = {"include": ["Japan", "India"], "exclude": ["China_Drone"]}
    raw["classes"]["drop_labels"] = ["D43"]
    # Tiny subsets make any group a large share, so the group-size guard is relaxed here
    # (it is tested separately in test_dedup_split.py).
    raw["split"].update(
        {
            "sequence_block_size": 3,
            "sequence_embargo": 1,
            "max_group_fraction": 0.6,
            # Fixture images are too small for ORB; verification has its own tests.
            "near_duplicate_verification": {"method": "none"},
            "embedding_candidates": {"method": "none"},
            **split_overrides,
        }
    )
    return raw


@pytest.fixture
def dataset_cfg() -> DatasetConfig:
    return DatasetConfig.model_validate(dataset_config_dict())


@pytest.fixture
def paths_cfg(mini_dataset: MiniDataset, tmp_path: Path) -> PathsConfig:
    return PathsConfig(data_root=mini_dataset.data_root, artifact_root=tmp_path / "artifacts")

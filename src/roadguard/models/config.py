"""Training configuration (``configs/baseline.yaml``, ``configs/smoke.yaml``).

A config may name a parent with ``extends: <file>``; mappings are merged recursively and the
child wins. Every hyperparameter passed to Ultralytics is listed here explicitly (with the
Ultralytics 8.4 defaults where we have no reason to differ), so a run is fully described by its
config file plus the commit SHA.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from roadguard.common.config import ConfigError, _Strict, _validate, load_yaml


class TrainParams(_Strict):
    imgsz: int = Field(default=640, ge=32)
    epochs: int = Field(default=100, ge=1)
    batch: int = Field(default=16, ge=1)
    patience: int = Field(default=20, ge=0)
    seed: int = 20221029
    deterministic: bool = True
    workers: int = Field(default=4, ge=0)
    optimizer: str = "auto"
    lr0: float = Field(default=0.01, gt=0)
    cos_lr: bool = False
    amp: bool = True
    # "cpu" or a CUDA index such as "0". Never auto: a silent CPU fallback on Colab would waste
    # the session, so a CUDA device that is not available is an error.
    device: str = "0"
    plots: bool = True
    cache: Literal[False, "disk", "ram"] = False


class AugmentParams(_Strict):
    """Ultralytics augmentation settings (8.4 defaults)."""

    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    close_mosaic: int = 10


class SubsetParams(_Strict):
    """Seeded image subsets for smoke runs. Sampling is random (not the first N lines, which
    are sorted by subset), so a small fraction still covers every country."""

    train_fraction: float = Field(default=1.0, gt=0, le=1)
    val_max_images: int | None = Field(default=None, ge=1)


class TrackingParams(_Strict):
    # Ultralytics' built-in MLflow callback switches itself on whenever mlflow is installed;
    # it is turned off unless this is true (configured tracking arrives in P2.3).
    mlflow: bool = False


class TrainConfig(_Strict):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    model: str  # e.g. yolo11n.pt (COCO-pretrained) or yolo11n.yaml (from scratch)
    dataset_config: Path = Path("configs/dataset.yaml")
    manifest_dir: Path = Path("data_splits/rdd2022")
    # Pin the split: training refuses to start on any other manifest. None only in tests.
    expected_manifest_sha256: str | None = None
    train: TrainParams = TrainParams()
    augment: AugmentParams = AugmentParams()
    subset: SubsetParams = SubsetParams()
    tracking: TrackingParams = TrackingParams()

    @model_validator(mode="after")
    def _check(self) -> TrainConfig:
        if self.train.device != "cpu" and not self.train.device.isdigit():
            raise ValueError("train.device must be 'cpu' or a CUDA index such as '0'")
        return self

    def fingerprint(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def ultralytics_kwargs(self) -> dict[str, Any]:
        """Hyperparameters passed straight to ``YOLO.train``."""
        kwargs = {**self.train.model_dump(), **self.augment.model_dump()}
        kwargs["device"] = (
            self.train.device if self.train.device == "cpu" else int(self.train.device)
        )
        return kwargs


def _merge(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_raw(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in seen:
        raise ConfigError(f"Circular 'extends' in {path}")
    raw = load_yaml(path)
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _merge(_load_raw(path.parent / parent, (*seen, resolved)), raw)


def load_train_config(path: str | Path) -> TrainConfig:
    p = Path(path)
    cfg: TrainConfig = _validate(TrainConfig, _load_raw(p), p)
    return cfg

"""Typed, validated configuration loading.

Configuration lives in YAML files under ``configs/``. Paths may reference environment
variables using ``${NAME}`` or ``${NAME:-default}`` so that the same code runs locally and
on Google Colab without hardcoded, developer-specific absolute paths.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SplitName = Literal["train", "val", "test"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test")

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or invalid."""


def expand_env(value: str, env: Mapping[str, str] | None = None) -> str:
    """Expand ``${NAME}`` / ``${NAME:-default}`` references in ``value``.

    An unset (or empty) variable without a default raises :class:`ConfigError` so that
    missing configuration fails loudly at startup rather than producing a wrong path.
    """
    environ = os.environ if env is None else env

    def _replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        current = environ.get(name)
        if current:
            return current
        if default is not None:
            return default
        raise ConfigError(f"Environment variable {name!r} is required but not set")

    return _ENV_PATTERN.sub(_replace, value)


def _expand_tree(obj: Any, env: Mapping[str, str] | None) -> Any:
    if isinstance(obj, str):
        return expand_env(obj, env)
    if isinstance(obj, dict):
        return {key: _expand_tree(val, env) for key, val in obj.items()}
    if isinstance(obj, list):
        return [_expand_tree(val, env) for val in obj]
    return obj


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping, raising :class:`ConfigError` on any problem."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Config file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {p} must contain a mapping at the top level")
    return data


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Strict):
    """Provenance of the raw dataset archive."""

    doi: str
    figshare_article_id: int
    archive_url: str
    archive_name: str
    archive_md5: str = Field(pattern=r"^[0-9a-f]{32}$")
    archive_size_bytes: int = Field(gt=0)
    file_list_url: str
    file_list_md5: str = Field(pattern=r"^[0-9a-f]{32}$")
    license: str | None = None


class LayoutConfig(_Strict):
    """Directory layout of each subset inside the extracted archive."""

    root_dirname: str
    images_subdir: str
    annotations_subdir: str
    labels_subdir: str
    image_extension: str = ".jpg"


class SubsetConfig(_Strict):
    include: tuple[str, ...]
    exclude: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> SubsetConfig:
        if not self.include:
            raise ValueError("subsets.include must list at least one subset")
        overlap = set(self.include) & set(self.exclude)
        if overlap:
            raise ValueError(f"subsets listed in both include and exclude: {sorted(overlap)}")
        return self


class ClassConfig(_Strict):
    names: dict[int, str]
    descriptions: dict[str, str] = Field(default_factory=dict)
    drop_labels: tuple[str, ...] = ()
    unknown_label_policy: Literal["error", "drop"] = "error"

    @field_validator("names")
    @classmethod
    def _contiguous(cls, names: dict[int, str]) -> dict[int, str]:
        if sorted(names) != list(range(len(names))):
            raise ValueError("class ids must be contiguous integers starting at 0")
        if len(set(names.values())) != len(names):
            raise ValueError("class names must be unique")
        return names

    @model_validator(mode="after")
    def _no_overlap(self) -> ClassConfig:
        overlap = set(self.names.values()) & set(self.drop_labels)
        if overlap:
            raise ValueError(f"labels both kept and dropped: {sorted(overlap)}")
        return self

    @property
    def name_to_id(self) -> dict[str, int]:
        return {name: idx for idx, name in self.names.items()}

    @property
    def num_classes(self) -> int:
        return len(self.names)


class BackgroundConfig(_Strict):
    keep: bool = True
    max_fraction: float | None = Field(default=None, ge=0.0, le=1.0)


class VerificationConfig(_Strict):
    """Geometric verification of pHash candidate pairs.

    ``none``: every pHash pair within the threshold is a grouping edge. ``orb_homography``:
    a candidate pair is an edge only if ORB matches between the two images (each downscaled
    so its longer side is at most ``max_side``) have at least ``min_inliers`` RANSAC
    homography inliers.
    """

    method: Literal["none", "orb_homography"] = "none"
    min_inliers: int = Field(default=15, ge=4)
    max_side: int = Field(default=640, ge=64)
    n_features: int = Field(default=1500, ge=100)
    ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    ransac_reproj_px: float = Field(default=5.0, gt=0.0)


class EmbeddingConfig(_Strict):
    """Extra near-duplicate candidates from a global image embedding.

    ``knn``: each image's ``k`` most similar images (cosine similarity of an ImageNet CNN
    embedding) within its subset become candidates alongside the pHash pairs. They catch the
    same place under different framing or lighting, which pHash misses. Like pHash pairs,
    they become grouping edges only after geometric verification.
    """

    method: Literal["none", "knn"] = "none"
    model: Literal["resnet18", "resnet50"] = "resnet18"
    image_size: int = Field(default=224, ge=32)
    k: int = Field(default=10, ge=1)


class SplitConfig(_Strict):
    seed: int
    ratios: dict[SplitName, float]
    sequence_block_size: int = Field(ge=1)
    sequence_embargo: int = Field(default=2, ge=0)
    phash_hamming_threshold: int = Field(ge=0, le=64)
    # Pairs are computed up to this distance in the hash stage so that thresholds can be
    # inspected and changed later without re-hashing; the split uses only pairs within
    # phash_hamming_threshold.
    phash_inspection_ceiling: int = Field(default=12, ge=0, le=64)
    near_duplicate_scope: Literal["subset", "global"] = "subset"
    # Fail the split if any group holds more than this fraction of its subset (guards against
    # transitive near-duplicate chaining collapsing a subset into one group).
    max_group_fraction: float = Field(default=0.02, gt=0.0, le=1.0)
    near_duplicate_verification: VerificationConfig = VerificationConfig()
    # What to do with a group above max_group_fraction: fail the split, or put it in train
    # (a real same-scene cluster must not dominate val/test).
    oversize_group_policy: Literal["fail", "train"] = "fail"
    embedding_candidates: EmbeddingConfig = EmbeddingConfig()
    # Per-subset pHash candidate threshold overriding phash_hamming_threshold (and raising the
    # inspection ceiling for that subset), for subsets whose same-scene pairs reach larger
    # distances. Requires near_duplicate_scope "subset".
    phash_subset_thresholds: dict[str, int] = Field(default_factory=dict)

    def threshold_for(self, subset: str) -> int:
        return self.phash_subset_thresholds.get(subset, self.phash_hamming_threshold)

    def ceiling_for(self, subset: str) -> int:
        return max(self.phash_inspection_ceiling, self.threshold_for(subset))

    @field_validator("ratios")
    @classmethod
    def _ratios(cls, ratios: dict[SplitName, float]) -> dict[SplitName, float]:
        if set(ratios) != set(SPLIT_NAMES):
            raise ValueError(f"split ratios must define exactly {SPLIT_NAMES}")
        if any(r <= 0 for r in ratios.values()):
            raise ValueError("split ratios must be positive")
        if abs(sum(ratios.values()) - 1.0) > 1e-6:
            raise ValueError("split ratios must sum to 1.0")
        return ratios

    @model_validator(mode="after")
    def _threshold_within_ceiling(self) -> SplitConfig:
        if self.phash_hamming_threshold > self.phash_inspection_ceiling:
            raise ValueError("phash_hamming_threshold must not exceed phash_inspection_ceiling")
        if self.phash_subset_thresholds and self.near_duplicate_scope != "subset":
            raise ValueError("phash_subset_thresholds requires near_duplicate_scope 'subset'")
        if self.embedding_candidates.method != "none":
            if self.near_duplicate_verification.method == "none":
                raise ValueError("embedding_candidates requires near_duplicate_verification")
            if self.near_duplicate_scope != "subset":
                raise ValueError("embedding_candidates requires near_duplicate_scope 'subset'")
        if any(not 0 <= t <= 64 for t in self.phash_subset_thresholds.values()):
            raise ValueError("phash_subset_thresholds values must be within 0..64")
        return self


class DatasetConfig(_Strict):
    name: str
    source: SourceConfig
    layout: LayoutConfig
    subsets: SubsetConfig
    classes: ClassConfig
    background: BackgroundConfig = BackgroundConfig()
    split: SplitConfig

    def fingerprint(self) -> str:
        """Stable SHA-256 of the semantic configuration (for run lineage)."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PathsConfig(_Strict):
    """Where data and artifacts live on the current machine."""

    data_root: Path
    artifact_root: Path

    def dataset_dir(self, layout: LayoutConfig) -> Path:
        return self.data_root / layout.root_dirname


def _validate(model: type[_Strict], data: dict[str, Any], source: Path) -> Any:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {source}:\n{exc}") from exc


def load_dataset_config(path: str | Path) -> DatasetConfig:
    p = Path(path)
    cfg: DatasetConfig = _validate(DatasetConfig, load_yaml(p), p)
    return cfg


def load_paths_config(
    path: str | Path,
    env: Mapping[str, str] | None = None,
    base_dir: str | Path | None = None,
) -> PathsConfig:
    """Load a paths file, expanding environment variables.

    Relative paths are resolved against ``base_dir`` (default: the current working
    directory), so commands should be run from the repository root.
    """
    p = Path(path)
    raw = _expand_tree(load_yaml(p), env)
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    for key in ("data_root", "artifact_root"):
        if key in raw and isinstance(raw[key], str):
            candidate = Path(raw[key])
            raw[key] = candidate if candidate.is_absolute() else (base / candidate).resolve()
    cfg: PathsConfig = _validate(PathsConfig, raw, p)
    return cfg

from __future__ import annotations

from pathlib import Path

import pytest

from roadguard.common.config import (
    ConfigError,
    DatasetConfig,
    expand_env,
    load_dataset_config,
    load_paths_config,
)
from tests.conftest import REPO_ROOT, dataset_config_dict


def test_repository_dataset_config_is_valid() -> None:
    cfg = load_dataset_config(REPO_ROOT / "configs" / "dataset.yaml")
    assert cfg.classes.names == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    assert cfg.classes.num_classes == 4
    assert "China_Drone" in cfg.subsets.exclude
    assert abs(sum(cfg.split.ratios.values()) - 1.0) < 1e-9


def test_fingerprint_is_stable_and_sensitive() -> None:
    a = DatasetConfig.model_validate(dataset_config_dict())
    b = DatasetConfig.model_validate(dataset_config_dict())
    c = DatasetConfig.model_validate(dataset_config_dict(seed=1))
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()


@pytest.mark.parametrize(
    ("value", "env", "expected"),
    [
        ("${A}", {"A": "x"}, "x"),
        ("${A:-d}", {}, "d"),
        ("${A:-d}", {"A": ""}, "d"),
        ("pre/${A}/post", {"A": "mid"}, "pre/mid/post"),
        ("no vars", {}, "no vars"),
    ],
)
def test_expand_env(value: str, env: dict[str, str], expected: str) -> None:
    assert expand_env(value, env) == expected


def test_expand_env_missing_required_var() -> None:
    with pytest.raises(ConfigError, match="REQUIRED_VAR"):
        expand_env("${REQUIRED_VAR}", {})


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["split"].update(ratios={"train": 0.5, "val": 0.2, "test": 0.2}),
        lambda d: d["split"].update(ratios={"train": 0.8, "val": 0.2}),
        lambda d: d["classes"].update(names={0: "D00", 2: "D20"}),
        lambda d: d["classes"].update(names={0: "D00", 1: "D00"}),
        lambda d: d["classes"].update(drop_labels=["D00"]),
        lambda d: d["subsets"].update(include=["Japan"], exclude=["Japan"]),
        lambda d: d["source"].update(archive_md5="not-an-md5"),
        lambda d: d.update(unexpected_key=1),
        lambda d: d["split"].update(phash_hamming_threshold=13, phash_inspection_ceiling=12),
        lambda d: d["split"].update(max_group_fraction=0),
    ],
)
def test_invalid_dataset_configs_rejected(mutate, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import yaml

    raw = dataset_config_dict()
    mutate(raw)
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_dataset_config(path)


def test_missing_config_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_dataset_config("does/not/exist.yaml")


def test_paths_relative_resolution_and_env_override(tmp_path: Path) -> None:
    cfg_path = REPO_ROOT / "configs" / "paths" / "local.yaml"
    default = load_paths_config(cfg_path, env={}, base_dir=tmp_path)
    assert default.data_root == (tmp_path / "data").resolve()
    assert default.artifact_root == (tmp_path / "artifacts").resolve()

    override = tmp_path / "elsewhere"
    custom = load_paths_config(
        cfg_path, env={"ROADGUARD_DATA_ROOT": str(override)}, base_dir=tmp_path
    )
    assert custom.data_root == override


def test_no_hardcoded_user_paths_in_source() -> None:
    offenders = []
    for path in (REPO_ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for marker in ("C:\\Users", "C:/Users", "/home/", "/Users/"):
            if marker in text:
                offenders.append(f"{path}: {marker}")
    assert not offenders


def test_verification_config_defaults_and_validation() -> None:
    from pydantic import ValidationError

    from roadguard.common.config import VerificationConfig

    assert VerificationConfig().method == "none"
    with pytest.raises(ValidationError):
        VerificationConfig(method="sift")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VerificationConfig(min_inliers=2)


def test_subset_thresholds_require_subset_scope() -> None:
    from pydantic import ValidationError

    from roadguard.common.config import DatasetConfig
    from tests.conftest import dataset_config_dict

    cfg = DatasetConfig.model_validate(dataset_config_dict(phash_subset_thresholds={"India": 16}))
    assert cfg.split.threshold_for("India") == 16
    assert cfg.split.ceiling_for("India") == 16
    assert cfg.split.threshold_for("Japan") == cfg.split.phash_hamming_threshold
    with pytest.raises(ValidationError, match="requires near_duplicate_scope"):
        DatasetConfig.model_validate(
            dataset_config_dict(
                phash_subset_thresholds={"India": 16}, near_duplicate_scope="global"
            )
        )

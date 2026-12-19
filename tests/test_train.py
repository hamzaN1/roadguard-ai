"""Training wrapper: config loading, split guards, run metadata (no Ultralytics needed),
plus one slow CPU smoke run through Ultralytics on the synthetic dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from roadguard.common.config import ConfigError, DatasetConfig, PathsConfig
from roadguard.data.pipeline import Context, load_hashes, run_convert, run_hashing, run_split
from roadguard.models import train as train_mod
from roadguard.models.config import TrainConfig, load_train_config
from roadguard.models.train import RunPlan, TrainSetupError, prepare_run, run_training
from tests.conftest import REPO_ROOT, MiniDataset, dataset_config_dict


@pytest.fixture
def converted(
    dataset_cfg: DatasetConfig, paths_cfg: PathsConfig, mini_dataset: MiniDataset, tmp_path: Path
) -> Path:
    """Synthetic dataset taken through hash -> split -> convert; returns a fake repo root."""
    ctx = Context(
        cfg=dataset_cfg,
        paths=paths_cfg,
        out_dir=paths_cfg.artifact_root / "datasets" / dataset_cfg.name,
    )
    run_hashing(ctx)
    run_split(ctx, load_hashes(ctx))
    run_convert(ctx)
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "configs" / "dataset.yaml").write_text(
        yaml.safe_dump(dataset_config_dict()), encoding="utf-8"
    )
    return repo


def _cfg(paths_cfg: PathsConfig, **overrides: Any) -> TrainConfig:
    manifest_dir = paths_cfg.artifact_root / "datasets" / "rdd2022" / "splits"
    raw: dict[str, Any] = {
        "name": "unit",
        "model": "yolo11n.yaml",
        "manifest_dir": str(manifest_dir),
        "train": {"device": "cpu", "epochs": 1, "imgsz": 64, "batch": 2, "workers": 0},
    }
    raw.update(overrides)
    return TrainConfig.model_validate(raw)


# ---------------------------------------------------------------- config
def test_repo_configs_load_and_smoke_extends_baseline() -> None:
    base = load_train_config(REPO_ROOT / "configs" / "baseline.yaml")
    smoke = load_train_config(REPO_ROOT / "configs" / "smoke.yaml")
    assert base.expected_manifest_sha256 == smoke.expected_manifest_sha256
    assert base.expected_manifest_sha256 and base.expected_manifest_sha256.startswith("27cd203f")
    assert smoke.train.epochs == 3 and smoke.train.imgsz == base.train.imgsz
    assert smoke.augment == base.augment
    assert smoke.subset.train_fraction == 0.1
    assert base.fingerprint() != smoke.fingerprint()
    kwargs = base.ultralytics_kwargs()
    assert kwargs["device"] == 0 and kwargs["mosaic"] == 1.0 and "test" not in kwargs


def test_config_rejects_bad_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="device"):
        TrainConfig.model_validate({"name": "x", "model": "m.pt", "train": {"device": "cuda"}})
    with pytest.raises(ValueError):
        TrainConfig.model_validate({"name": "x", "model": "m.pt", "unknown": 1})
    loop = tmp_path / "a.yaml"
    loop.write_text("extends: a.yaml\nname: x\nmodel: m.pt\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Circular"):
        load_train_config(loop)


# ---------------------------------------------------------------- prepare_run
def test_prepare_run_writes_train_val_only(converted: Path, paths_cfg: PathsConfig) -> None:
    plan = prepare_run(_cfg(paths_cfg), paths_cfg, repo_root=converted)
    data = yaml.safe_load(plan.data_yaml.read_text(encoding="utf-8"))
    assert set(data) == {"path", "train", "val", "names"}  # no test key
    assert data["names"] == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    meta = json.loads((plan.run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "prepared"
    assert meta["images_used"] == meta["images_available"]
    assert len(meta["manifest_sha256"]) == 64 and meta["env"]["git"] is not None


def test_prepare_run_samples_subsets(converted: Path, paths_cfg: PathsConfig) -> None:
    cfg = _cfg(paths_cfg, subset={"train_fraction": 0.5, "val_max_images": 1})
    meta = prepare_run(cfg, paths_cfg, repo_root=converted).meta
    assert meta["images_used"]["val"] == 1
    assert meta["images_used"]["train"] == round(meta["images_available"]["train"] * 0.5)
    again = prepare_run(cfg, paths_cfg, repo_root=converted).meta
    assert again["list_sha256"] == meta["list_sha256"]  # seeded


def test_prepare_run_rejects_test_image_in_train_list(
    converted: Path, paths_cfg: PathsConfig
) -> None:
    yolo = paths_cfg.artifact_root / "datasets" / "rdd2022" / "yolo"
    test_image = (yolo / "test.txt").read_text(encoding="utf-8").splitlines()[0]
    with (yolo / "train.txt").open("a", encoding="utf-8") as f:
        f.write(test_image + "\n")
    with pytest.raises(TrainSetupError, match=r"not train images"):
        prepare_run(_cfg(paths_cfg), paths_cfg, repo_root=converted)


def test_prepare_run_rejects_unpinned_manifest(converted: Path, paths_cfg: PathsConfig) -> None:
    cfg = _cfg(paths_cfg, expected_manifest_sha256="0" * 64)
    with pytest.raises(TrainSetupError, match="pinned"):
        prepare_run(cfg, paths_cfg, repo_root=converted)


def test_existing_run_and_resume_guards(converted: Path, paths_cfg: PathsConfig) -> None:
    cfg = _cfg(paths_cfg)
    with pytest.raises(TrainSetupError, match="Nothing to resume"):
        prepare_run(cfg, paths_cfg, repo_root=converted, resume=True)
    plan = prepare_run(cfg, paths_cfg, repo_root=converted)
    plan.last_checkpoint.parent.mkdir(parents=True)
    plan.last_checkpoint.write_bytes(b"x")
    with pytest.raises(TrainSetupError, match="already holds a run"):
        prepare_run(cfg, paths_cfg, repo_root=converted)
    resumed = prepare_run(cfg, paths_cfg, repo_root=converted, resume=True)
    assert resumed.resume and len(resumed.meta["resumed_at"]) == 1
    changed = _cfg(paths_cfg, train={"device": "cpu", "epochs": 2})
    with pytest.raises(TrainSetupError, match="Config changed"):
        prepare_run(changed, paths_cfg, repo_root=converted, resume=True)


# ---------------------------------------------------------------- run_training
def test_run_training_records_timings(converted: Path, paths_cfg: PathsConfig) -> None:
    plan = prepare_run(_cfg(paths_cfg), paths_cfg, repo_root=converted)

    def fake(p: RunPlan) -> None:
        (p.run_dir / "results.csv").write_text(
            "epoch,time,metrics/mAP50(B)\n1,10.0,0.1\n2,22.0,0.2\n3,33.0,0.3\n", encoding="utf-8"
        )

    meta = run_training(plan, trainer=fake)
    assert meta["status"] == "finished" and meta["epochs_completed"] == 3
    assert meta["seconds_per_epoch_median"] == 11.0 and meta["seconds_per_epoch_first"] == 10.0


def test_run_training_marks_failure(converted: Path, paths_cfg: PathsConfig) -> None:
    plan = prepare_run(_cfg(paths_cfg), paths_cfg, repo_root=converted)

    def boom(p: RunPlan) -> None:
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        run_training(plan, trainer=boom)
    meta = json.loads((plan.run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "failed"


def test_gpu_device_without_cuda_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(TrainSetupError, match="CUDA is not available"):
        train_mod._require_device("0")


# ---------------------------------------------------------------- Ultralytics smoke (slow)
@pytest.mark.slow
@pytest.mark.train
def test_cpu_smoke_run_through_ultralytics(converted: Path, paths_cfg: PathsConfig) -> None:
    pytest.importorskip("ultralytics")
    cfg = _cfg(
        paths_cfg,
        train={
            "device": "cpu",
            "epochs": 1,
            "imgsz": 64,
            "batch": 4,
            "workers": 0,
            "amp": False,
            "plots": False,
            "deterministic": True,
        },
    )
    meta = run_training(prepare_run(cfg, paths_cfg, repo_root=converted))
    run_dir = paths_cfg.artifact_root / "runs" / "unit"
    assert meta["status"] == "finished" and meta["epochs_completed"] == 1
    assert (run_dir / "weights" / "last.pt").is_file()
    assert (run_dir / "weights" / "best.pt").is_file() and "best_checkpoint_sha256" in meta
    assert (run_dir / "results.csv").is_file() and (run_dir / "args.yaml").is_file()
    args = yaml.safe_load((run_dir / "args.yaml").read_text(encoding="utf-8"))
    assert Path(args["data"]).resolve() == (run_dir / "data.yaml").resolve()

"""YOLO training wrapper: a pinned split, train/val only, and run metadata next to the weights.

Layout under ``<artifact_root>/runs/<name>/``::

    data.yaml train.txt val.txt   written here; data.yaml has no ``test`` key, so no training or
                                  validation code path can read the test split
    run_meta.json                 config, fingerprints, manifest SHA-256, git state, env, timings
    weights/ results.csv args.yaml ...   written by Ultralytics

The test split is evaluated once, after model selection, by a separate entry point (P2.4).
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from roadguard.common.config import PathsConfig, load_dataset_config
from roadguard.common.env_info import collect_env_info
from roadguard.common.hashing import sha256_file
from roadguard.common.reporting import write_json
from roadguard.data.manifest import load_manifest
from roadguard.models.config import TrainConfig

TRAIN_SPLITS = ("train", "val")


class TrainSetupError(RuntimeError):
    """The run cannot start safely (wrong manifest, leaked lists, existing run, no GPU)."""


@dataclass(frozen=True)
class RunPlan:
    cfg: TrainConfig
    run_dir: Path
    data_yaml: Path
    resume: bool
    meta: dict[str, Any]

    @property
    def last_checkpoint(self) -> Path:
        return self.run_dir / "weights" / "last.pt"


def _read_list(path: Path) -> list[str]:
    if not path.is_file():
        raise TrainSetupError(f"{path} not found; run `roadguard convert` first.")
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def _check_lists_against_manifest(
    lists: dict[str, list[str]], manifest: pd.DataFrame
) -> dict[str, int]:
    """Every image in a split's list must belong to that split in the manifest."""
    split_of = dict(zip(manifest["image_id"], manifest["split"], strict=True))
    counts: dict[str, int] = {}
    for split, images in lists.items():
        wrong = [p for p in images if split_of.get(Path(p).stem) != split]
        if wrong:
            raise TrainSetupError(
                f"{len(wrong)} images in {split}.txt are not {split} images in the manifest, "
                f"e.g. {wrong[:3]}. Re-run `roadguard convert` with the committed manifest."
            )
        counts[split] = len(images)
    return counts


def _sample(images: list[str], *, fraction: float = 1.0, cap: int | None, seed: int) -> list[str]:
    n = round(len(images) * fraction)
    if cap is not None:
        n = min(n, cap)
    if n >= len(images):
        return images
    return sorted(random.Random(seed).sample(images, max(n, 1)))


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8", newline="\n")


def prepare_run(
    cfg: TrainConfig, paths: PathsConfig, *, repo_root: Path, resume: bool = False
) -> RunPlan:
    """Check the split and write the run's image lists, data.yaml and initial run_meta.json."""
    ds_cfg = load_dataset_config(repo_root / cfg.dataset_config)
    manifest_dir = repo_root / cfg.manifest_dir
    manifest = load_manifest(manifest_dir)  # raises if manifest.csv was modified
    manifest_sha = sha256_file(manifest_dir / "manifest.csv")
    if cfg.expected_manifest_sha256 and manifest_sha != cfg.expected_manifest_sha256:
        raise TrainSetupError(
            f"Manifest SHA-256 {manifest_sha} != pinned {cfg.expected_manifest_sha256}."
        )

    run_dir = (paths.artifact_root / "runs" / cfg.name).resolve()
    meta_path = run_dir / "run_meta.json"
    last = run_dir / "weights" / "last.pt"
    if resume:
        if not last.is_file():
            raise TrainSetupError(f"Nothing to resume: {last} does not exist.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["config_fingerprint"] != cfg.fingerprint():
            raise TrainSetupError("Config changed since the run started; use a new run name.")
        meta.setdefault("resumed_at", []).append(datetime.now(UTC).isoformat())
        write_json(meta_path, meta)
        return RunPlan(cfg, run_dir, run_dir / "data.yaml", True, meta)
    if last.is_file():
        raise TrainSetupError(f"{run_dir} already holds a run; pass --resume or rename it.")

    yolo_dir = paths.artifact_root / "datasets" / ds_cfg.name / "yolo"
    full = {split: _read_list(yolo_dir / f"{split}.txt") for split in TRAIN_SPLITS}
    full_counts = _check_lists_against_manifest(full, manifest)
    seed = cfg.train.seed
    chosen = {
        "train": _sample(full["train"], fraction=cfg.subset.train_fraction, cap=None, seed=seed),
        "val": _sample(full["val"], cap=cfg.subset.val_max_images, seed=seed + 1),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    for split, images in chosen.items():
        _write_lines(run_dir / f"{split}.txt", images)
    data = {
        "path": run_dir.as_posix(),
        "train": (run_dir / "train.txt").as_posix(),
        "val": (run_dir / "val.txt").as_posix(),
        "names": {int(k): v for k, v in ds_cfg.classes.names.items()},
    }
    data_yaml = run_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    meta = {
        "name": cfg.name,
        "created_at": datetime.now(UTC).isoformat(),
        "config": cfg.model_dump(mode="json"),
        "config_fingerprint": cfg.fingerprint(),
        "dataset_config_fingerprint": ds_cfg.fingerprint(),
        "manifest_sha256": manifest_sha,
        "images_available": full_counts,
        "images_used": {split: len(images) for split, images in chosen.items()},
        "list_sha256": {split: sha256_file(run_dir / f"{split}.txt") for split in chosen},
        "env": collect_env_info(repo_root),
        "status": "prepared",
    }
    write_json(meta_path, meta)
    return RunPlan(cfg, run_dir, data_yaml, False, meta)


def _epoch_timings(results_csv: Path) -> dict[str, Any]:
    if not results_csv.is_file():
        return {"epochs_completed": 0}
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    times = df["time"].astype(float)  # cumulative seconds since (re)start
    per_epoch = times.diff().fillna(times.iloc[0])
    per_epoch = per_epoch[per_epoch > 0]  # a resume restarts the clock
    return {
        "epochs_completed": int(df["epoch"].max()),
        "seconds_per_epoch_median": float(per_epoch.median()) if len(per_epoch) else None,
        "seconds_per_epoch_first": float(per_epoch.iloc[0]) if len(per_epoch) else None,
    }


def _require_device(device: str) -> None:
    if device == "cpu":
        return
    import torch

    if not torch.cuda.is_available():
        raise TrainSetupError(
            f"train.device is {device!r} but CUDA is not available. Switch the runtime to a GPU "
            "(or set train.device: cpu explicitly)."
        )


def run_training(
    plan: RunPlan, *, trainer: Callable[[RunPlan], None] | None = None
) -> dict[str, Any]:
    """Train (or resume) and finalise run_meta.json. ``trainer`` is injectable for tests."""
    _require_device(plan.cfg.train.device)
    meta_path = plan.run_dir / "run_meta.json"
    meta = dict(plan.meta)
    meta["status"] = "running"
    write_json(meta_path, meta)
    start = time.time()
    try:
        (trainer or _ultralytics_train)(plan)
    except BaseException:
        meta["status"] = "failed"
        meta["wall_seconds"] = round(time.time() - start, 1)
        write_json(meta_path, meta)
        raise
    meta["status"] = "finished"
    meta["finished_at"] = datetime.now(UTC).isoformat()
    meta["wall_seconds"] = round(time.time() - start, 1)
    meta.update(_epoch_timings(plan.run_dir / "results.csv"))
    init = Path(plan.cfg.model)  # pretrained weights are downloaded to the working directory
    if init.suffix == ".pt" and init.is_file():
        meta["init_weights_sha256"] = sha256_file(init)
    best = plan.run_dir / "weights" / "best.pt"
    if best.is_file():
        meta["best_checkpoint_sha256"] = sha256_file(best)
    write_json(meta_path, meta)
    return meta


def _ultralytics_train(plan: RunPlan) -> None:
    # Never let Ultralytics pip-install packages into the pinned environment.
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO, settings  # type: ignore[attr-defined]

    if settings.get("mlflow") != plan.cfg.tracking.mlflow:
        settings.update({"mlflow": plan.cfg.tracking.mlflow})  # type: ignore[no-untyped-call]
    if plan.resume:
        YOLO(str(plan.last_checkpoint)).train(resume=True)
        return
    YOLO(plan.cfg.model).train(
        data=str(plan.data_yaml),
        project=str(plan.run_dir.parent),
        name=plan.run_dir.name,
        exist_ok=True,
        save_period=-1,
        val=True,
        **plan.cfg.ultralytics_kwargs(),
    )

"""Capture the software/hardware environment for run metadata and reproducibility."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

TRACKED_PACKAGES: tuple[str, ...] = (
    "roadguard",
    "numpy",
    "opencv-python",
    "opencv-python-headless",
    "pillow",
    "pandas",
    "pydantic",
    "imagehash",
    "torch",
    "torchvision",
    "ultralytics",
    "mlflow",
)


def _package_versions(packages: tuple[str, ...]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_state(repo_dir: Path) -> dict[str, Any]:
    def _run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    sha = _run("rev-parse", "HEAD")
    status = _run("status", "--porcelain")
    return {
        "commit": sha,
        "dirty": None if status is None else bool(status),
        "branch": _run("rev-parse", "--abbrev-ref", "HEAD"),
    }


def _torch_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False}
    info: dict[str, Any] = {
        "available": True,
        "version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": (
            torch.backends.cudnn.version()  # type: ignore[no-untyped-call,unused-ignore]
            if torch.cuda.is_available()
            else None
        ),
    }
    if torch.cuda.is_available():
        info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def collect_env_info(
    repo_dir: str | Path | None = None, include_torch: bool = True
) -> dict[str, Any]:
    """Return a JSON-serialisable description of the runtime environment."""
    repo = Path(repo_dir) if repo_dir is not None else Path.cwd()
    info: dict[str, Any] = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": _package_versions(TRACKED_PACKAGES),
        "git": _git_state(repo),
    }
    try:
        import cv2

        info["opencv_build"] = cv2.__version__
    except ImportError:
        info["opencv_build"] = None
    if include_torch:
        info["torch"] = _torch_info()
    return info


def write_env_info(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    info = collect_env_info(**kwargs)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    return info

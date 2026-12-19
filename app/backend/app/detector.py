"""Model loading, isolated from the HTTP layer.

The detector is loaded once at startup. If no checkpoint is configured, the file is missing or
the Ultralytics runtime is not installed, the API still starts, ``/ready`` reports the model as
unavailable with the reason, and inference requests answer 503 with that reason.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.config import Settings

log = logging.getLogger(__name__)


class ModelUnavailableError(RuntimeError):
    """No usable model: not configured, artifact missing, or runtime not installed."""


@dataclass(frozen=True)
class Box:
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class ModelInfo:
    name: str
    artifact_uri: str
    sha256: str | None
    class_names: list[str]
    provenance: dict[str, Any] = field(default_factory=dict)


class Detector(Protocol):
    info: ModelInfo

    def predict(self, image_path: Path) -> list[Box]: ...


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class UltralyticsDetector:
    """YOLO checkpoint (``.pt`` or exported format) run through the Ultralytics runtime."""

    def __init__(self, settings: Settings) -> None:
        path = settings.model_path
        if path is None:
            raise ModelUnavailableError("No model configured (set ROADGUARD_MODEL_PATH)")
        if not path.is_file():
            raise ModelUnavailableError(f"Model artifact not found: {path}")
        try:
            yolo: Any = importlib.import_module("ultralytics").YOLO
        except ImportError as exc:
            raise ModelUnavailableError(
                "The Ultralytics runtime is not installed in this image "
                "(build the API with INSTALL_INFERENCE=true)"
            ) from exc
        self._model: Any = yolo(str(path))
        self._conf = settings.model_conf
        self._imgsz = settings.model_imgsz
        names = getattr(self._model, "names", None) or dict(enumerate(settings.class_names))
        self._names = {int(k): str(v) for k, v in dict(names).items()}
        self.info = ModelInfo(
            name=settings.model_name,
            artifact_uri=str(path),
            sha256=file_sha256(path),
            class_names=[self._names[k] for k in sorted(self._names)],
            provenance={"conf": self._conf, "imgsz": self._imgsz},
        )

    def predict(self, image_path: Path) -> list[Box]:
        results: Any = self._model.predict(
            str(image_path), conf=self._conf, imgsz=self._imgsz, verbose=False
        )
        boxes: list[Box] = []
        for result in results:
            data = result.boxes
            for xyxy, conf, cls in zip(
                data.xyxy.tolist(), data.conf.tolist(), data.cls.tolist(), strict=True
            ):
                boxes.append(
                    Box(self._names.get(int(cls), str(int(cls))), float(conf), *map(float, xyxy))
                )
        return boxes


class DetectorRegistry:
    """Holds the loaded detector, or the reason there is none."""

    def __init__(self) -> None:
        self._detector: Detector | None = None
        self._error: str | None = "Model not loaded yet"

    def load(self, settings: Settings) -> None:
        try:
            self.set(UltralyticsDetector(settings))
            log.info("model loaded", extra={"model": settings.model_name})
        except ModelUnavailableError as exc:
            self._detector, self._error = None, str(exc)
            log.warning("model unavailable", extra={"reason": str(exc)})

    def set(self, detector: Detector | None, error: str | None = None) -> None:
        self._detector = detector
        self._error = None if detector is not None else (error or "Model not loaded")

    def get(self) -> Detector:
        if self._detector is None:
            raise ModelUnavailableError(self._error or "Model not loaded")
        return self._detector

    def status(self) -> dict[str, Any]:
        if self._detector is None:
            return {"loaded": False, "error": self._error}
        info = self._detector.info
        return {
            "loaded": True,
            "name": info.name,
            "artifact_uri": info.artifact_uri,
            "sha256": info.sha256,
            "class_names": info.class_names,
        }


registry = DetectorRegistry()

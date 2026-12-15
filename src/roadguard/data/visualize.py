"""Annotation visualisation for audit spot-checks.

Rendered samples contain dataset imagery, so they are written to an ignored folder and are
not committed until the RDD2022 licence permits redistribution.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from roadguard.data.records import ImageRecord

_PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207)]


def draw_boxes(
    image: NDArray[Any], boxes: pd.DataFrame, label_colors: dict[str, int]
) -> NDArray[Any]:
    canvas: NDArray[Any] = np.array(image, copy=True)
    labels = boxes["label"].astype(str).tolist()
    coords = boxes[["xmin", "ymin", "xmax", "ymax"]].to_numpy(dtype=float).astype(int)
    for label, (x0, y0, x1, y1) in zip(labels, coords.tolist(), strict=True):
        color = _PALETTE[label_colors.setdefault(label, len(label_colors)) % len(_PALETTE)]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        cv2.putText(
            canvas,
            label,
            (x0, max(y0 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_samples(
    records: Sequence[ImageRecord],
    boxes: pd.DataFrame,
    out_dir: Path,
    per_subset: int = 4,
    seed: int = 0,
) -> list[Path]:
    """Render ``per_subset`` random annotated images per subset into ``out_dir``."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    colors: dict[str, int] = {}
    written: list[Path] = []
    by_subset: dict[str, list[ImageRecord]] = {}
    for rec in records:
        by_subset.setdefault(rec.subset, []).append(rec)
    for _subset, recs in sorted(by_subset.items()):
        picks = rng.choice(len(recs), size=min(per_subset, len(recs)), replace=False)
        for i in sorted(int(p) for p in picks):
            rec = recs[i]
            image = cv2.imdecode(np.fromfile(str(rec.image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            drawn = draw_boxes(image, boxes[boxes["image_id"] == rec.image_id], colors)
            path = out_dir / f"{rec.image_id}_annotated.jpg"
            ok, buf = cv2.imencode(".jpg", drawn)
            if ok:
                buf.tofile(str(path))
                written.append(path)
    return written

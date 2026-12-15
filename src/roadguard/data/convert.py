"""Convert VOC annotations to YOLO-format label files.

YOLO format: one line per object, ``class cx cy w h``, all coordinates normalised to [0, 1]
by the *actual* image width/height.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from roadguard.data.classes import ClassMapper
from roadguard.data.voc import VocAnnotation, VocBox


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class ConversionStats:
    kept_per_class: Counter[int] = field(default_factory=Counter)
    dropped_per_label: Counter[str] = field(default_factory=Counter)
    clipped_boxes: int = 0
    degenerate_boxes_removed: int = 0
    images: int = 0
    background_images: int = 0

    def merge(self, other: ConversionStats) -> None:
        self.kept_per_class.update(other.kept_per_class)
        self.dropped_per_label.update(other.dropped_per_label)
        self.clipped_boxes += other.clipped_boxes
        self.degenerate_boxes_removed += other.degenerate_boxes_removed
        self.images += other.images
        self.background_images += other.background_images

    def as_dict(self) -> dict[str, object]:
        return {
            "images": self.images,
            "background_images": self.background_images,
            "kept_per_class": {str(k): v for k, v in sorted(self.kept_per_class.items())},
            "dropped_per_label": dict(sorted(self.dropped_per_label.items())),
            "clipped_boxes": self.clipped_boxes,
            "degenerate_boxes_removed": self.degenerate_boxes_removed,
        }


def voc_box_to_yolo(
    box: VocBox, img_w: int, img_h: int, class_id: int
) -> tuple[YoloBox | None, bool]:
    """Convert one box. Returns ``(yolo_box_or_None, was_clipped)``.

    Boxes are clipped to the image; a box with no positive area after clipping is
    returned as ``None`` (degenerate) and must be counted by the caller.
    """
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"invalid image size {img_w}x{img_h}")
    # Swapped or zero-size coordinates are not "repaired": they are rejected and counted.
    if box.xmax <= box.xmin or box.ymax <= box.ymin:
        return None, False
    cx0, cy0 = min(max(box.xmin, 0.0), img_w), min(max(box.ymin, 0.0), img_h)
    cx1, cy1 = min(max(box.xmax, 0.0), img_w), min(max(box.ymax, 0.0), img_h)
    clipped = (cx0, cy0, cx1, cy1) != (box.xmin, box.ymin, box.xmax, box.ymax)
    w, h = cx1 - cx0, cy1 - cy0
    if w <= 0 or h <= 0:
        return None, clipped
    return (
        YoloBox(
            class_id=class_id,
            cx=(cx0 + w / 2) / img_w,
            cy=(cy0 + h / 2) / img_h,
            w=w / img_w,
            h=h / img_h,
        ),
        clipped,
    )


def yolo_to_voc_box(yolo: YoloBox, img_w: int, img_h: int, label: str) -> VocBox:
    """Inverse transform (used for round-trip validation)."""
    w, h = yolo.w * img_w, yolo.h * img_h
    x0, y0 = yolo.cx * img_w - w / 2, yolo.cy * img_h - h / 2
    return VocBox(label, x0, y0, x0 + w, y0 + h)


def convert_annotation(
    ann: VocAnnotation | None, img_w: int, img_h: int, mapper: ClassMapper
) -> tuple[list[YoloBox], ConversionStats]:
    """Convert all boxes of one image. ``ann=None`` means a background image."""
    stats = ConversionStats(images=1)
    out: list[YoloBox] = []
    for box in ann.boxes if ann is not None else ():
        class_id = mapper.map(box.label)
        if class_id is None:
            stats.dropped_per_label[box.label.strip()] += 1
            continue
        yolo, clipped = voc_box_to_yolo(box, img_w, img_h, class_id)
        stats.clipped_boxes += int(clipped)
        if yolo is None:
            stats.degenerate_boxes_removed += 1
            continue
        stats.kept_per_class[class_id] += 1
        out.append(yolo)
    if not out:
        stats.background_images = 1
    return out, stats


def write_yolo_labels(path: Path, boxes: list[YoloBox]) -> None:
    """Write a label file; an empty file marks an explicit background image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"{b.to_line()}\n" for b in boxes)
    path.write_text(text, encoding="utf-8", newline="\n")


def label_path_for(image_path: Path) -> Path:
    """Ultralytics convention: replace the last ``images`` path component with ``labels``."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"No 'images' directory component in {image_path}")

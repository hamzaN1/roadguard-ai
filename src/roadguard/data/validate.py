"""Validation of YOLO label files produced by the converter."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

_EPS = 1e-6


@dataclass(frozen=True)
class LabelIssue:
    path: str
    line: int
    message: str


def validate_label_text(text: str, num_classes: int, path: str = "<memory>") -> list[LabelIssue]:
    issues: list[LabelIssue] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            issues.append(LabelIssue(path, lineno, "blank line"))
            continue
        tokens = line.split()
        if len(tokens) != 5:
            issues.append(LabelIssue(path, lineno, f"expected 5 values, got {len(tokens)}"))
            continue
        try:
            class_id = int(tokens[0])
            cx, cy, w, h = (float(t) for t in tokens[1:])
        except ValueError:
            issues.append(LabelIssue(path, lineno, "non-numeric value"))
            continue
        if not 0 <= class_id < num_classes:
            issues.append(LabelIssue(path, lineno, f"class id {class_id} out of range"))
        if w <= 0 or h <= 0:
            issues.append(LabelIssue(path, lineno, "non-positive width/height"))
        if any(not -_EPS <= v <= 1 + _EPS for v in (cx, cy, w, h)):
            issues.append(LabelIssue(path, lineno, "coordinate outside [0, 1]"))
        elif (
            cx - w / 2 < -_EPS
            or cx + w / 2 > 1 + _EPS
            or cy - h / 2 < -_EPS
            or cy + h / 2 > 1 + _EPS
        ):
            issues.append(LabelIssue(path, lineno, "box extends outside the image"))
        if line in seen:
            issues.append(LabelIssue(path, lineno, "duplicate line"))
        seen.add(line)
    return issues


def validate_label_file(path: Path, num_classes: int) -> list[LabelIssue]:
    return validate_label_text(path.read_text(encoding="utf-8"), num_classes, str(path))


def validate_labels(
    image_paths: Iterable[Path],
    num_classes: int,
    label_path_for: Callable[[Path], Path],
) -> tuple[int, list[LabelIssue]]:
    """Validate the label file of every image. A missing label file is an error, because
    the converter writes an explicit (empty) file for background images."""
    checked = 0
    issues: list[LabelIssue] = []
    for image_path in image_paths:
        label_path = label_path_for(image_path)
        checked += 1
        if not label_path.is_file():
            issues.append(LabelIssue(str(label_path), 0, "missing label file"))
            continue
        issues.extend(validate_label_file(label_path, num_classes))
    return checked, issues

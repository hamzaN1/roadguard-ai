"""Defensive parsing of PASCAL-VOC-style XML annotations (as used by RDD2022).

Parsing never silently "fixes" data: anomalies are returned as issue codes so the audit can
count them and the conversion step can apply an explicit, documented policy.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# Issue codes (stable strings; used in audit CSVs).
MISSING_SIZE = "missing_size"
OBJECT_WITHOUT_NAME = "object_without_name"
OBJECT_WITHOUT_BNDBOX = "object_without_bndbox"
INVALID_COORDINATE = "invalid_coordinate"
DEGENERATE_BOX = "degenerate_box"
OUT_OF_BOUNDS_BOX = "out_of_bounds_box"


class VocParseError(ValueError):
    """Raised when an annotation file cannot be parsed at all."""


@dataclass(frozen=True)
class VocBox:
    label: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin


@dataclass(frozen=True)
class VocAnnotation:
    xml_path: Path
    filename: str | None
    width: int | None
    height: int | None
    boxes: tuple[VocBox, ...]
    issues: tuple[str, ...] = field(default_factory=tuple)


def _positive_int(text: str | None) -> int | None:
    if text is None:
        return None
    try:
        value = round(float(text.strip()))
    except ValueError:
        return None
    return value if value > 0 else None


def parse_voc(path: str | Path) -> VocAnnotation:
    """Parse one VOC XML file.

    Raises :class:`VocParseError` for unreadable/malformed XML. Recoverable problems
    (missing size, objects without names or boxes, non-numeric coordinates) are recorded
    in ``issues`` and the offending object is skipped.
    """
    xml_path = Path(path)
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise VocParseError(f"Cannot parse annotation {xml_path}: {exc}") from exc
    if root.tag != "annotation":
        raise VocParseError(f"{xml_path}: root element is <{root.tag}>, expected <annotation>")

    issues: list[str] = []
    size = root.find("size")
    width = _positive_int(size.findtext("width")) if size is not None else None
    height = _positive_int(size.findtext("height")) if size is not None else None
    if width is None or height is None:
        issues.append(MISSING_SIZE)

    boxes: list[VocBox] = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        if not name:
            issues.append(OBJECT_WITHOUT_NAME)
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            issues.append(OBJECT_WITHOUT_BNDBOX)
            continue
        try:
            coords = [
                float((bnd.findtext(k) or "").strip()) for k in ("xmin", "ymin", "xmax", "ymax")
            ]
        except ValueError:
            issues.append(INVALID_COORDINATE)
            continue
        boxes.append(VocBox(name, *coords))

    filename = root.findtext("filename")
    return VocAnnotation(
        xml_path=xml_path,
        filename=filename.strip() if filename else None,
        width=width,
        height=height,
        boxes=tuple(boxes),
        issues=tuple(issues),
    )


def box_issues(box: VocBox, width: int | None, height: int | None) -> list[str]:
    """Return geometric issue codes for ``box`` relative to the image size."""
    issues: list[str] = []
    if box.xmax <= box.xmin or box.ymax <= box.ymin:
        issues.append(DEGENERATE_BOX)
    if (
        width is not None
        and height is not None
        and (box.xmin < 0 or box.ymin < 0 or box.xmax > width or box.ymax > height)
    ):
        issues.append(OUT_OF_BOUNDS_BOX)
    return issues

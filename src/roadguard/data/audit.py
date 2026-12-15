"""Dataset audit: image readability, annotation pairing/validity and class statistics.

Every number in the generated report is derived from the CSV tables written alongside it,
so the report is traceable and reproducible.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from roadguard.data.records import ImageRecord
from roadguard.data.voc import VocParseError, box_issues, parse_voc

MISSING_XML = "missing_xml"
XML_PARSE_ERROR = "xml_parse_error"
UNREADABLE_IMAGE = "unreadable_image"
SIZE_MISMATCH = "size_mismatch"


@dataclass
class AuditResult:
    images: pd.DataFrame  # one row per image
    boxes: pd.DataFrame  # one row per annotated object
    issues: pd.DataFrame  # one row per (image, issue)


def read_image_size(path: Path, decode: bool) -> tuple[int, int] | None:
    """Return ``(width, height)`` or ``None`` if the image is unreadable.

    The header is read with Pillow (fast). With ``decode=True`` the full image is decoded
    with OpenCV to catch truncated/corrupt files that have a valid header.
    """
    try:
        with Image.open(path) as img:
            size = img.size
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return None
    if decode:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if decoded is None:
            return None
        size = (int(decoded.shape[1]), int(decoded.shape[0]))
    return int(size[0]), int(size[1])


def audit_records(
    records: Iterable[ImageRecord], *, decode_images: bool = False, progress: bool = False
) -> AuditResult:
    image_rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []

    def _issue(rec: ImageRecord, code: str, detail: str = "") -> None:
        issue_rows.append(
            {"image_id": rec.image_id, "subset": rec.subset, "issue": code, "detail": detail}
        )

    iterator = tqdm(list(records), desc="audit", disable=not progress)
    for rec in iterator:
        size = read_image_size(rec.image_path, decode_images)
        if size is None:
            _issue(rec, UNREADABLE_IMAGE)
        img_w, img_h = size if size else (None, None)

        xml_w = xml_h = None
        n_objects = 0
        if rec.xml_path is None:
            _issue(rec, MISSING_XML)
        else:
            try:
                ann = parse_voc(rec.xml_path)
            except VocParseError as exc:
                _issue(rec, XML_PARSE_ERROR, str(exc))
                ann = None
            if ann is not None:
                xml_w, xml_h = ann.width, ann.height
                for code in ann.issues:
                    _issue(rec, code)
                ref_w, ref_h = (img_w, img_h) if size else (xml_w, xml_h)
                for idx, box in enumerate(ann.boxes):
                    codes = box_issues(box, ref_w, ref_h)
                    for code in codes:
                        _issue(rec, code, f"object {idx} ({box.label})")
                    box_rows.append(
                        {
                            "image_id": rec.image_id,
                            "subset": rec.subset,
                            "object_index": idx,
                            "label": box.label,
                            "xmin": box.xmin,
                            "ymin": box.ymin,
                            "xmax": box.xmax,
                            "ymax": box.ymax,
                            "rel_area": (
                                (box.width * box.height) / (ref_w * ref_h)
                                if ref_w and ref_h
                                else np.nan
                            ),
                            "issues": ";".join(codes),
                        }
                    )
                n_objects = len(ann.boxes)

        size_mismatch = bool(size and xml_w and xml_h and (xml_w, xml_h) != (img_w, img_h))
        if size_mismatch:
            _issue(rec, SIZE_MISMATCH, f"image {img_w}x{img_h} vs xml {xml_w}x{xml_h}")

        image_rows.append(
            {
                "image_id": rec.image_id,
                "subset": rec.subset,
                "sequence_index": rec.sequence_index,
                "readable": size is not None,
                "img_width": img_w,
                "img_height": img_h,
                "xml_present": rec.xml_path is not None,
                "xml_width": xml_w,
                "xml_height": xml_h,
                "size_mismatch": size_mismatch,
                "n_objects": n_objects,
            }
        )

    return AuditResult(
        images=pd.DataFrame(image_rows),
        boxes=pd.DataFrame(
            box_rows,
            columns=[
                "image_id",
                "subset",
                "object_index",
                "label",
                "xmin",
                "ymin",
                "xmax",
                "ymax",
                "rel_area",
                "issues",
            ],
        ),
        issues=pd.DataFrame(issue_rows, columns=["image_id", "subset", "issue", "detail"]),
    )


def summarize(result: AuditResult, kept_labels: Iterable[str]) -> dict[str, pd.DataFrame]:
    """Derive the summary tables used in the audit report."""
    images, boxes, issues = result.images, result.boxes, result.issues
    kept = set(kept_labels)

    per_subset = images.groupby("subset").agg(
        images=("image_id", "count"),
        unreadable=("readable", lambda s: int((~s).sum())),
        missing_xml=("xml_present", lambda s: int((~s).sum())),
        size_mismatch=("size_mismatch", "sum"),
        images_without_objects=("n_objects", lambda s: int((s == 0).sum())),
        objects=("n_objects", "sum"),
    )
    if not boxes.empty:
        kept_per_image = boxes[boxes["label"].isin(kept)].groupby("image_id").size()
        bg = images["image_id"].map(kept_per_image).fillna(0).eq(0)
        per_subset["images_without_kept_objects"] = bg.groupby(images["subset"]).sum()
    else:
        per_subset["images_without_kept_objects"] = per_subset["images"]
    per_subset = per_subset.reset_index()

    if boxes.empty:
        label_set = pd.DataFrame(columns=["label", "instances", "images", "subsets", "kept"])
        counts = pd.DataFrame()
        box_size = pd.DataFrame()
    else:
        label_set = (
            boxes.groupby("label")
            .agg(
                instances=("image_id", "count"),
                images=("image_id", "nunique"),
                subsets=("subset", lambda s: ",".join(sorted(set(s)))),
            )
            .reset_index()
            .sort_values("instances", ascending=False)
        )
        label_set["kept"] = label_set["label"].isin(kept)
        counts = boxes.pivot_table(
            index="subset", columns="label", values="image_id", aggfunc="count", fill_value=0
        )
        counts["total"] = counts.sum(axis=1)
        counts = counts.reset_index()
        box_size = (
            boxes.groupby("label")["rel_area"].describe(percentiles=[0.05, 0.5, 0.95]).reset_index()
        )

    issue_counts = (
        issues.groupby(["issue", "subset"]).size().rename("count").reset_index()
        if not issues.empty
        else pd.DataFrame(columns=["issue", "subset", "count"])
    )
    resolutions = (
        images.dropna(subset=["img_width"])
        .groupby(["subset", "img_width", "img_height"])
        .size()
        .rename("images")
        .reset_index()
    )
    return {
        "per_subset": per_subset,
        "label_set": label_set,
        "counts_by_subset_label": counts,
        "box_rel_area": box_size,
        "issue_counts": issue_counts,
        "resolutions": resolutions,
    }

from __future__ import annotations

from pathlib import Path

import pytest

from roadguard.data.classes import ClassMapper
from roadguard.data.convert import (
    YoloBox,
    convert_annotation,
    label_path_for,
    voc_box_to_yolo,
    write_yolo_labels,
    yolo_to_voc_box,
)
from roadguard.data.validate import validate_label_text, validate_labels
from roadguard.data.voc import VocAnnotation, VocBox

MAPPER = ClassMapper({"D00": 0, "D10": 1, "D20": 2, "D40": 3}, frozenset({"D43"}))


def test_known_answer_conversion() -> None:
    yolo, clipped = voc_box_to_yolo(VocBox("D00", 10, 20, 30, 60), 100, 200, 0)
    assert not clipped
    assert yolo == YoloBox(
        0, pytest.approx(0.2), pytest.approx(0.2), pytest.approx(0.2), pytest.approx(0.2)
    )
    assert yolo is not None
    assert yolo.to_line() == "0 0.200000 0.200000 0.200000 0.200000"


def test_full_image_box() -> None:
    yolo, _ = voc_box_to_yolo(VocBox("D40", 0, 0, 640, 480), 640, 480, 3)
    assert yolo is not None
    assert (yolo.cx, yolo.cy, yolo.w, yolo.h) == (0.5, 0.5, 1.0, 1.0)


def test_clipping_is_reported() -> None:
    yolo, clipped = voc_box_to_yolo(VocBox("D00", -10, 0, 50, 120), 100, 100, 0)
    assert clipped and yolo is not None
    assert yolo.cx == pytest.approx(0.25) and yolo.w == pytest.approx(0.5)
    assert yolo.h == pytest.approx(1.0)


@pytest.mark.parametrize(
    "box",
    [
        VocBox("D00", 10, 10, 10, 20),  # zero width
        VocBox("D00", 30, 10, 10, 20),  # swapped x
        VocBox("D00", 150, 10, 200, 20),  # entirely outside -> zero width after clip
    ],
)
def test_degenerate_boxes_rejected(box: VocBox) -> None:
    yolo, _ = voc_box_to_yolo(box, 100, 100, 0)
    assert yolo is None


def test_invalid_image_size() -> None:
    with pytest.raises(ValueError):
        voc_box_to_yolo(VocBox("D00", 0, 0, 1, 1), 0, 100, 0)


@pytest.mark.parametrize("box", [VocBox("D00", 3, 7, 91, 55), VocBox("D10", 0.5, 0.5, 99.5, 99.5)])
def test_round_trip(box: VocBox) -> None:
    yolo, _ = voc_box_to_yolo(box, 100, 100, 0)
    assert yolo is not None
    back = yolo_to_voc_box(yolo, 100, 100, box.label)
    for a, b in zip(
        (back.xmin, back.ymin, back.xmax, back.ymax),
        (box.xmin, box.ymin, box.xmax, box.ymax),
        strict=True,
    ):
        assert a == pytest.approx(b, abs=1e-3)


def test_convert_annotation_stats() -> None:
    ann = VocAnnotation(
        xml_path=Path("x.xml"),
        filename="x.jpg",
        width=100,
        height=100,
        boxes=(
            VocBox("D00", 0, 0, 10, 10),
            VocBox("D43", 0, 0, 10, 10),
            VocBox("D40", 90, 90, 110, 110),
            VocBox("D10", 5, 5, 5, 9),
        ),
    )
    boxes, stats = convert_annotation(ann, 100, 100, MAPPER)
    assert [b.class_id for b in boxes] == [0, 3]
    assert stats.dropped_per_label == {"D43": 1}
    assert stats.clipped_boxes == 1
    assert stats.degenerate_boxes_removed == 1
    assert stats.background_images == 0


def test_background_image() -> None:
    boxes, stats = convert_annotation(None, 100, 100, MAPPER)
    assert boxes == [] and stats.background_images == 1


def test_label_path_for() -> None:
    p = Path("root") / "Japan" / "train" / "images" / "Japan_000001.jpg"
    assert label_path_for(p) == Path("root") / "Japan" / "train" / "labels" / "Japan_000001.txt"
    with pytest.raises(ValueError):
        label_path_for(Path("no") / "images_here.jpg")


def test_write_and_validate_roundtrip(tmp_path: Path) -> None:
    img = tmp_path / "images" / "a.jpg"
    bg = tmp_path / "images" / "b.jpg"
    write_yolo_labels(label_path_for(img), [YoloBox(1, 0.5, 0.5, 0.2, 0.2)])
    write_yolo_labels(label_path_for(bg), [])
    checked, issues = validate_labels([img, bg], 4, label_path_for)
    assert checked == 2 and issues == []
    assert label_path_for(bg).read_text(encoding="utf-8") == ""


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("4 0.5 0.5 0.1 0.1", "out of range"),
        ("-1 0.5 0.5 0.1 0.1", "out of range"),
        ("0 1.5 0.5 0.1 0.1", "outside [0, 1]"),
        ("0 0.5 0.5 0 0.1", "non-positive"),
        ("0 0.95 0.5 0.2 0.1", "extends outside"),
        ("0 0.5 0.5 0.1", "expected 5 values"),
        ("x 0.5 0.5 0.1 0.1", "non-numeric"),
        ("0 0.5 0.5 0.1 0.1\n0 0.5 0.5 0.1 0.1", "duplicate"),
        ("0 0.5 0.5 0.1 0.1\n\n", "blank line"),
    ],
)
def test_validator_detects_bad_labels(text: str, message: str) -> None:
    issues = validate_label_text(text, 4)
    assert any(message in i.message for i in issues), issues


def test_validator_missing_file(tmp_path: Path) -> None:
    _, issues = validate_labels([tmp_path / "images" / "nolabel.jpg"], 4, label_path_for)
    assert issues and issues[0].message == "missing label file"

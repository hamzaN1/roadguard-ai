from __future__ import annotations

from pathlib import Path

import pytest

from roadguard.data.classes import ClassMapper, UnknownLabelError
from roadguard.data.voc import (
    DEGENERATE_BOX,
    INVALID_COORDINATE,
    MISSING_SIZE,
    OBJECT_WITHOUT_BNDBOX,
    OBJECT_WITHOUT_NAME,
    OUT_OF_BOUNDS_BOX,
    VocBox,
    VocParseError,
    box_issues,
    parse_voc,
)
from tests.conftest import write_xml


def test_parse_normal(tmp_path: Path) -> None:
    p = tmp_path / "a.xml"
    write_xml(p, "a.jpg", [("D00", 1, 2, 10, 20), (" D40 ", 5.5, 6.5, 7.5, 8.5)], size=(600, 600))
    ann = parse_voc(p)
    assert (ann.width, ann.height, ann.filename) == (600, 600, "a.jpg")
    assert [b.label for b in ann.boxes] == ["D00", "D40"]
    assert ann.boxes[1].xmin == 5.5
    assert ann.issues == ()


def test_parse_missing_size_is_reported(tmp_path: Path) -> None:
    p = tmp_path / "a.xml"
    write_xml(p, "a.jpg", [("D00", 1, 2, 10, 20)], size=None)
    ann = parse_voc(p)
    assert ann.width is None and MISSING_SIZE in ann.issues
    assert len(ann.boxes) == 1


def test_parse_recoverable_object_problems(tmp_path: Path) -> None:
    p = tmp_path / "a.xml"
    p.write_text(
        "<annotation><size><width>10</width><height>10</height></size>"
        "<object><name></name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>"
        "<object><name>D00</name></object>"
        "<object><name>D10</name><bndbox><xmin>a</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>"
        "<object><name>D20</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>2</xmax><ymax>2</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )
    ann = parse_voc(p)
    assert [b.label for b in ann.boxes] == ["D20"]
    assert set(ann.issues) == {OBJECT_WITHOUT_NAME, OBJECT_WITHOUT_BNDBOX, INVALID_COORDINATE}


@pytest.mark.parametrize("content", ["<annotation><unclosed></annotation>", "<other/>", ""])
def test_parse_malformed_raises(tmp_path: Path, content: str) -> None:
    p = tmp_path / "bad.xml"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(VocParseError):
        parse_voc(p)


def test_parse_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(VocParseError):
        parse_voc(tmp_path / "missing.xml")


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        (VocBox("D00", 0, 0, 10, 10), []),
        (VocBox("D00", 0, 0, 100, 50), []),  # touching the border is valid
        (VocBox("D00", 10, 0, 10, 10), [DEGENERATE_BOX]),
        (VocBox("D00", 20, 0, 10, 10), [DEGENERATE_BOX]),
        (VocBox("D00", -1, 0, 10, 10), [OUT_OF_BOUNDS_BOX]),
        (VocBox("D00", 0, 0, 101, 10), [OUT_OF_BOUNDS_BOX]),
    ],
)
def test_box_issues(box: VocBox, expected: list[str]) -> None:
    assert box_issues(box, 100, 50) == expected


def test_box_issues_unknown_size_skips_bounds() -> None:
    assert box_issues(VocBox("D00", -5, 0, 1e6, 10), None, None) == []


def test_class_mapper(dataset_cfg) -> None:  # type: ignore[no-untyped-def]
    mapper = ClassMapper.from_config(dataset_cfg.classes)
    assert [mapper.map(x) for x in ("D00", "D10", "D20", "D40")] == [0, 1, 2, 3]
    assert mapper.map(" D40 ") == 3
    assert mapper.map("D43") is None  # explicitly dropped in the fixture config
    with pytest.raises(UnknownLabelError, match="D44"):
        mapper.map("D44")
    with pytest.raises(UnknownLabelError):
        mapper.map("d00")  # case variants must be mapped explicitly


def test_class_mapper_drop_policy() -> None:
    mapper = ClassMapper({"D00": 0}, frozenset(), unknown_policy="drop")
    assert mapper.map("anything") is None

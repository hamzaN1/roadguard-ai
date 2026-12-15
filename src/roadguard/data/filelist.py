"""Parse the official RDD2022 file listing (Windows ``tree /F`` output) published on figshare.

This lets us measure archive composition (counts, pairing, filename numbering) before the
13 GB archive is downloaded. It describes the *published listing*, not the extracted data;
the audit of the extracted archive remains the authoritative source.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import pandas as pd

from roadguard.data.records import sequence_index

_DIR_LINE = re.compile(r"^(?P<indent>[| ]*)[+\\]---(?P<name>.+?)\s*$")
_FILE_LINE = re.compile(r"^[| ]*\s+(?P<name>\S.*\.\w+)\s*$")


@dataclass(frozen=True)
class ListedFile:
    subset: str
    split: str
    kind: str
    filename: str

    @property
    def stem(self) -> str:
        return self.filename.rsplit(".", 1)[0]


def parse_file_list(text: str) -> list[ListedFile]:
    """Parse ``tree /F`` text into files tagged with subset / split / folder kind.

    ``tree /F`` lists a folder's files before its sub-folders, so every file line belongs to
    the most recently opened folder.
    """
    files: list[ListedFile] = []
    current: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        dir_match = _DIR_LINE.match(line)
        if dir_match:
            depth = len(dir_match.group("indent")) // 4
            current = [*current[:depth], dir_match.group("name").strip()]
            continue
        file_match = _FILE_LINE.match(line)
        if file_match and len(current) >= 3:
            files.append(
                ListedFile(
                    subset=current[0],
                    split=current[1],
                    kind=current[-1],
                    filename=file_match.group("name").strip(),
                )
            )
    return files


def summarize_file_list(files: list[ListedFile]) -> pd.DataFrame:
    """One row per subset: image/xml counts, pairing and filename-numbering statistics."""
    by_key: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for f in files:
        by_key[(f.subset, f.split, f.kind)].add(f.stem)

    rows = []
    for subset in sorted({f.subset for f in files}):
        train_imgs = by_key.get((subset, "train", "images"), set())
        train_xmls = by_key.get((subset, "train", "xmls"), set())
        test_imgs = by_key.get((subset, "test", "images"), set())
        indices = sorted(i for s in train_imgs if (i := sequence_index(s)) is not None)
        gaps = sum(1 for a, b in pairwise(indices) if b - a > 1)
        rows.append(
            {
                "subset": subset,
                "train_images": len(train_imgs),
                "train_xmls": len(train_xmls),
                "train_images_without_xml": len(train_imgs - train_xmls),
                "train_xmls_without_image": len(train_xmls - train_imgs),
                "test_images_unlabelled": len(test_imgs),
                "test_xmls": len(by_key.get((subset, "test", "xmls"), set())),
                "train_index_min": indices[0] if indices else None,
                "train_index_max": indices[-1] if indices else None,
                "train_index_gaps": gaps,
            }
        )
    return pd.DataFrame(rows)


def load_and_summarize(path: str | Path) -> pd.DataFrame:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return summarize_file_list(parse_file_list(text))

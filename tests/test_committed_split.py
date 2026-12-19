"""The committed RDD2022 split is intact, leakage-free and reproducible from committed inputs.

Uses only files in ``data_splits/rdd2022/`` and ``configs/dataset.yaml``: no images needed.
The grouping edges (``split_edges.csv``) were produced in Colab by ``verify``; this test checks
that the deterministic part of the split (grouping, oversize policy, seeded assignment) gives
the committed manifest byte for byte.
"""

from __future__ import annotations

import hashlib
import io
import json

import pandas as pd
import pytest

from roadguard.common.config import SPLIT_NAMES, load_dataset_config
from roadguard.data.manifest import load_manifest
from roadguard.data.split import build_split_manifest, check_isolation

from .conftest import REPO_ROOT

SPLIT_DIR = REPO_ROOT / "data_splits" / "rdd2022"
EDGES = SPLIT_DIR / "split_edges.csv"

pytestmark = pytest.mark.skipif(not EDGES.is_file(), reason="committed split not present")


@pytest.fixture(scope="module")
def committed() -> pd.DataFrame:
    return load_manifest(SPLIT_DIR)  # raises if manifest.csv differs from csv_sha256


@pytest.fixture(scope="module")
def edges() -> pd.DataFrame:
    return pd.read_csv(EDGES)


def test_meta_matches_manifest(committed: pd.DataFrame, edges: pd.DataFrame) -> None:
    meta = json.loads((SPLIT_DIR / "manifest_meta.json").read_text(encoding="utf-8"))
    assert meta["rows"] == len(committed)
    assert meta["split_counts"] == committed["split"].value_counts().to_dict()
    assert meta["near_duplicate_pairs_used"] == len(edges)
    full = load_dataset_config(REPO_ROOT / "configs" / "dataset.yaml")
    assert meta["config_fingerprint"] == full.fingerprint()
    cfg = full.split
    assert meta["seed"] == cfg.seed
    assert meta["max_group_fraction"] == cfg.max_group_fraction


def test_no_leakage(committed: pd.DataFrame, edges: pd.DataFrame) -> None:
    assert set(committed["split"]) <= set(SPLIT_NAMES)
    assert check_isolation(committed, edges) == []
    leakage = json.loads((SPLIT_DIR / "leakage.json").read_text(encoding="utf-8"))
    assert leakage["count"] == 0


def test_rebuild_is_byte_identical(committed: pd.DataFrame, edges: pd.DataFrame) -> None:
    cfg = load_dataset_config(REPO_ROOT / "configs" / "dataset.yaml").split
    rebuilt = build_split_manifest(
        committed[["image_id", "subset", "sequence_index", "sha256"]].copy(),
        ratios=cfg.ratios,
        seed=cfg.seed,
        block_size=cfg.sequence_block_size,
        embargo=cfg.sequence_embargo,
        near_pairs=edges,
        max_group_fraction=cfg.max_group_fraction,
        oversize_policy=cfg.oversize_group_policy,
    )
    buf = io.StringIO()
    rebuilt.sort_values("image_id").to_csv(buf, index=False, lineterminator="\n")
    meta = json.loads((SPLIT_DIR / "manifest_meta.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(buf.getvalue().encode()).hexdigest() == meta["csv_sha256"]

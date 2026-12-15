"""Tests for embedding nearest-neighbour candidates (numpy only; no torch needed)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from roadguard.data.embed import knn_pairs, load_image


def _unit(rows: list[list[float]]) -> np.ndarray:
    a = np.array(rows, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_knn_pairs_within_subset_ordered_and_deduplicated() -> None:
    ids = ["x1", "x0", "x2", "y0", "y1"]
    subsets = ["X", "X", "X", "Y", "Y"]
    emb = _unit([[1, 0], [1, 0.1], [0, 1], [1, 0], [1, 0.05]])
    out = knn_pairs(ids, subsets, emb, k=1)
    pairs = set(zip(out["image_a"], out["image_b"], strict=True))
    # x0/x1 are mutual nearest neighbours: one row only; x2's neighbour is x0 (closer than x1).
    assert pairs == {("x0", "x1"), ("x0", "x2"), ("y0", "y1")}
    assert (out["image_a"] < out["image_b"]).all()
    assert not any(a[0] != b[0] for a, b in pairs)  # never across subsets


def test_knn_pairs_k_larger_than_subset_and_chunking() -> None:
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(7, 4)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = [f"i{n}" for n in range(7)]
    full = knn_pairs(ids, ["S"] * 7, emb, k=50)
    assert len(full) == 21  # every pair once, no self pairs
    for chunk in (1, 2, 3):
        small = knn_pairs(ids, ["S"] * 7, emb, k=2, chunk=chunk)
        assert small.equals(knn_pairs(ids, ["S"] * 7, emb, k=2, chunk=1000))


def test_knn_pairs_min_cosine_and_singleton_subset() -> None:
    emb = _unit([[1, 0], [0, 1], [1, 0]])
    out = knn_pairs(["a", "b", "c"], ["S", "S", "T"], emb, k=1, min_cosine=0.5)
    assert out.empty  # a-b are orthogonal; c is alone in its subset


@pytest.mark.parametrize("size", [32, 64])
def test_load_image_shape_and_normalisation(tmp_path, size: int) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "im.jpg"
    Image.new("RGB", (300, 120), (124, 116, 104)).save(path)
    arr = load_image(path, size)
    assert arr.shape == (3, size, size) and arr.dtype == np.float32
    assert np.abs(arr).max() < 0.1  # the ImageNet mean colour maps to about zero

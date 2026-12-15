"""Global image embeddings and within-subset nearest neighbours as near-duplicate candidates.

pHash only proposes pairs whose overall layout is nearly identical. The same place photographed
with different framing or lighting can have a large pHash distance, so a CNN embedding (ImageNet
weights, global average pooling, L2-normalised) proposes each image's ``k`` most similar images
in its subset as extra candidates. Candidates still have to pass the geometric check.

The model needs the ``train`` extra (torch, torchvision); the neighbour search is numpy only.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image
from tqdm import tqdm

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path: Path, size: int) -> NDArray[np.float32]:
    """RGB image resized (not cropped) to ``size`` x ``size``, ImageNet-normalised, CHW."""
    with Image.open(path) as im:
        im.draft("RGB", (size * 2, size * 2))  # fast reduced JPEG decode for large frames
        rgb = im.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = (np.asarray(rgb, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def build_model(name: str, *, pretrained: bool = True) -> Any:
    """Torchvision backbone with the classifier removed (outputs pooled features)."""
    import torch
    import torchvision

    builders = {
        "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.DEFAULT),
        "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.DEFAULT),
    }
    if name not in builders:
        raise ValueError(f"unknown embedding model {name!r}; choose from {sorted(builders)}")
    builder, weights = builders[name]
    model = builder(weights=weights if pretrained else None)
    model.fc = torch.nn.Identity()
    return model.eval()


def compute_embeddings(
    paths: Sequence[Path],
    *,
    model_name: str = "resnet50",
    image_size: int = 224,
    batch_size: int = 32,
    workers: int = 2,
    pretrained: bool = True,
    progress: bool = False,
) -> NDArray[np.float32]:
    """L2-normalised embeddings, one row per path, in input order."""
    import torch

    model = build_model(model_name, pretrained=pretrained)
    out: list[NDArray[np.float32]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool, torch.inference_mode():
        batches = range(0, len(paths), batch_size)
        for start in tqdm(batches, desc="embed", disable=not progress):
            chunk = paths[start : start + batch_size]
            images = list(pool.map(lambda p: load_image(p, image_size), chunk))
            feats = model(torch.from_numpy(np.stack(images))).numpy().astype(np.float32)
            out.append(feats)
    if not out:
        return np.zeros((0, 0), dtype=np.float32)
    emb = np.concatenate(out)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return (emb / np.maximum(norms, 1e-12)).astype(np.float32)


def knn_pairs(
    image_ids: Sequence[str],
    subsets: Sequence[str],
    embeddings: NDArray[np.float32],
    *,
    k: int,
    min_cosine: float = -1.0,
    chunk: int = 2048,
) -> pd.DataFrame:
    """Each image's ``k`` most similar images (cosine) within its subset, as unordered pairs.

    Pairs are returned once, with ``image_a < image_b``, keeping the cosine similarity and
    ``rank``: the better of the two neighbour ranks (1 = nearest neighbour).
    """
    ids = np.asarray(image_ids)
    subs = np.asarray(subsets)
    found: dict[tuple[str, str], tuple[float, int]] = {}
    for subset in sorted(set(subs.tolist())):
        idx = np.flatnonzero(subs == subset)
        if len(idx) < 2:
            continue
        emb = embeddings[idx]
        kk = min(k, len(idx) - 1)
        for start in range(0, len(idx), chunk):
            sims = emb[start : start + chunk] @ emb.T
            rows = np.arange(sims.shape[0])
            sims[rows, start + rows] = -np.inf  # exclude self
            top = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
            top_sims = np.take_along_axis(sims, top, axis=1)
            top = np.take_along_axis(top, np.argsort(-top_sims, axis=1, kind="stable"), axis=1)
            for r, cols in enumerate(top):
                a = str(ids[idx[start + r]])
                for rank, c in enumerate(cols, start=1):
                    sim = float(sims[r, c])
                    if sim < min_cosine:
                        continue
                    b = str(ids[idx[c]])
                    key = (a, b) if a < b else (b, a)
                    old_sim, old_rank = found.get(key, (sim, rank))
                    found[key] = (max(old_sim, sim), min(old_rank, rank))
    rows_out = [(a, b, round(sim, 6), rank) for (a, b), (sim, rank) in sorted(found.items())]
    return pd.DataFrame(rows_out, columns=["image_a", "image_b", "cosine", "rank"])

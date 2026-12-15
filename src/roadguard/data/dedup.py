"""Exact and near-duplicate detection, and sequence-adjacency similarity analysis.

* Exact duplicates: identical SHA-256 of file bytes.
* Near duplicates: 64-bit perceptual hash (pHash) within a Hamming-distance threshold.
* Adjacency profile: how similar images with nearby filename indices are compared with
  random pairs. This is the evidence used to choose ``split.sequence_block_size``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from PIL import Image
from tqdm import tqdm

from roadguard.common.hashing import sha256_file
from roadguard.data.records import ImageRecord

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_hashes(records: Iterable[ImageRecord], *, progress: bool = False) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in tqdm(list(records), desc="hash", disable=not progress):
        try:
            with Image.open(rec.image_path) as img:
                phash = str(imagehash.phash(img))
        except OSError:
            phash = None
        rows.append(
            {
                "image_id": rec.image_id,
                "subset": rec.subset,
                "sequence_index": rec.sequence_index,
                "sha256": sha256_file(rec.image_path),
                "phash": phash,
            }
        )
    return pd.DataFrame(rows)


def phash_to_uint64(hexes: Sequence[str]) -> NDArray[np.uint64]:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def popcount64(x: NDArray[np.uint64]) -> NDArray[np.uint8]:
    """Number of set bits of each uint64 element."""
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.asarray(np.bitwise_count(x), dtype=np.uint8)
    as_bytes = x.astype(np.uint64).view(np.uint8).reshape(*x.shape, 8)
    return np.asarray(_POPCOUNT_LUT[as_bytes].sum(axis=-1), dtype=np.uint8)


def exact_duplicate_groups(hashes: pd.DataFrame) -> list[list[str]]:
    dup = hashes[hashes.duplicated("sha256", keep=False)]
    return [sorted(g["image_id"]) for _, g in dup.groupby("sha256")]


def near_duplicate_pairs(
    hashes: pd.DataFrame, threshold: int, scope: str = "subset", chunk: int = 1024
) -> pd.DataFrame:
    """All image pairs whose pHash Hamming distance is ``<= threshold``.

    Pairwise comparison is vectorised in chunks: O(n^2) popcounts per scope group, which is
    tractable for ~10k images per subset.
    """
    valid = hashes.dropna(subset=["phash"])
    groups = valid.groupby("subset") if scope == "subset" else [("all", valid)]
    rows: list[tuple[str, str, int]] = []
    for _, group in groups:
        ids = group["image_id"].to_numpy()
        values = phash_to_uint64(group["phash"].tolist())
        n = len(values)
        for start in range(0, n, chunk):
            block = values[start : start + chunk]
            dist = popcount64(block[:, None] ^ values[None, :])
            ii, jj = np.nonzero(dist <= threshold)
            for i, j in zip(ii, jj, strict=True):
                gi = start + int(i)
                if int(j) > gi:
                    rows.append((str(ids[gi]), str(ids[j]), int(dist[i, j])))
    return pd.DataFrame(rows, columns=["image_a", "image_b", "distance"])


def adjacency_profile(
    hashes: pd.DataFrame,
    lags: Sequence[int] = (1, 2, 3, 5, 10, 25, 50, 100),
    n_random: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """pHash distance statistics for image pairs whose filename indices differ by ``lag``,
    plus a random-pair baseline (``lag = -1``) per subset."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    valid = hashes.dropna(subset=["phash", "sequence_index"])
    for subset, group in valid.groupby("subset"):
        by_index = dict(
            zip(
                group["sequence_index"].astype(int),
                phash_to_uint64(group["phash"].tolist()),
                strict=True,
            )
        )
        indices = np.array(sorted(by_index))
        values = np.array([by_index[i] for i in indices], dtype=np.uint64)

        def _stats(dist: NDArray[np.uint8], lag: int, subset: str = str(subset)) -> dict[str, Any]:
            if dist.size == 0:
                return {"subset": subset, "lag": lag, "pairs": 0}
            return {
                "subset": subset,
                "lag": lag,
                "pairs": int(dist.size),
                "p10": float(np.percentile(dist, 10)),
                "p25": float(np.percentile(dist, 25)),
                "median": float(np.median(dist)),
            }

        for lag in lags:
            a = [by_index[i] for i in indices if i + lag in by_index]
            b = [by_index[i + lag] for i in indices if i + lag in by_index]
            dist = popcount64(np.array(a, dtype=np.uint64) ^ np.array(b, dtype=np.uint64))
            rows.append(_stats(dist, lag))
        if len(values) > 1:
            ia = rng.integers(0, len(values), n_random)
            ib = rng.integers(0, len(values), n_random)
            keep = ia != ib
            rows.append(_stats(popcount64(values[ia[keep]] ^ values[ib[keep]]), -1))
    return pd.DataFrame(rows)


def suggest_block_size(profile: pd.DataFrame, tolerance: float = 0.9) -> dict[str, int | None]:
    """Heuristic per subset: the smallest lag at which even the most similar 10 % of
    adjacent pairs are about as different as random pairs (p10 >= tolerance * random p10).
    ``None`` means no tested lag satisfied the criterion. A human must review the profile."""
    out: dict[str, int | None] = {}
    for subset, group in profile.groupby("subset"):
        random_row = group[group["lag"] == -1]
        if random_row.empty or "p10" not in group:
            out[str(subset)] = None
            continue
        target = tolerance * float(random_row["p10"].iloc[0])
        lagged = group[(group["lag"] > 0) & group["p10"].notna()].sort_values("lag")
        hit = lagged[lagged["p10"] >= target]
        out[str(subset)] = int(hit["lag"].iloc[0]) if not hit.empty else None
    return out

"""Exact and near-duplicate detection, and sequence-adjacency similarity analysis.

* Exact duplicates: identical SHA-256 of file bytes.
* Near duplicates: 64-bit perceptual hash (pHash) within a Hamming-distance threshold.
* Geometric check: ORB matches + RANSAC homography inliers, an independent test that a
  pHash pair shows the same scene (used to choose ``split.phash_hamming_threshold``).
* Adjacency profile: how similar images with nearby filename indices are compared with
  random pairs. This is the evidence used to choose ``split.sequence_block_size``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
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


_REDUCED_GRAYSCALE = {
    8: cv2.IMREAD_REDUCED_GRAYSCALE_8,
    4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
    2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
}


def _load_gray(path: Path, max_side: int) -> NDArray[np.uint8]:
    """Grayscale image downscaled so its longer side is at most ``max_side`` pixels.

    Large JPEGs are decoded at a reduced scale (1/2, 1/4 or 1/8, never below ``max_side``)
    before the final resize, which makes 4K frames much cheaper to load.
    """
    with Image.open(path) as im:
        longest = max(im.size)
    flag = next(
        (f for factor, f in _REDUCED_GRAYSCALE.items() if longest / factor >= max_side),
        cv2.IMREAD_GRAYSCALE,
    )
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    scale = max_side / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return np.asarray(image, dtype=np.uint8)


@dataclass(frozen=True)
class OrbFeatures:
    """Keypoint coordinates (N x 2, float32) and ORB descriptors (N x 32, uint8)."""

    points: NDArray[np.float32]
    descriptors: NDArray[np.uint8]


def orb_features(path: Path, *, max_side: int = 640, n_features: int = 1500) -> OrbFeatures:
    orb = cv2.ORB.create(nfeatures=n_features)
    keypoints, descriptors = orb.detectAndCompute(_load_gray(path, max_side), None)
    if descriptors is None or len(keypoints) == 0:
        return OrbFeatures(np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8))
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return OrbFeatures(points, np.asarray(descriptors, dtype=np.uint8))


def match_inliers(
    a: OrbFeatures, b: OrbFeatures, *, ratio: float = 0.75, ransac_reproj_px: float = 5.0
) -> int:
    """RANSAC-homography inliers among Lowe-ratio-tested ORB matches from ``a`` to ``b``.
    Returns 0 when fewer than 4 matches survive the ratio test."""
    if len(a.points) < 4 or len(b.points) < 4:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [
        pair[0]
        for pair in matcher.knnMatch(a.descriptors, b.descriptors, k=2)
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    if len(good) < 4:
        return 0
    src = a.points[[m.queryIdx for m in good]].reshape(-1, 1, 2)
    dst = b.points[[m.trainIdx for m in good]].reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_reproj_px)
    return 0 if mask is None else int(mask.sum())


def geometric_inliers(
    path_a: Path,
    path_b: Path,
    *,
    max_side: int = 640,
    n_features: int = 1500,
    ratio: float = 0.75,
    ransac_reproj_px: float = 5.0,
) -> int:
    """Number of RANSAC-homography inliers among ratio-test ORB matches between two images.

    A geometric check that two images show the same scene from a similar viewpoint. It is
    independent of the pHash, which only compares low-frequency layout. Images of
    different places sharing a generic road layout produce few geometrically consistent
    matches.
    """
    return match_inliers(
        orb_features(path_a, max_side=max_side, n_features=n_features),
        orb_features(path_b, max_side=max_side, n_features=n_features),
        ratio=ratio,
        ransac_reproj_px=ransac_reproj_px,
    )


def verify_pairs(
    pairs: pd.DataFrame,
    path_of: Callable[[str], Path],
    *,
    min_inliers: int = 15,
    max_side: int = 640,
    n_features: int = 1500,
    ratio: float = 0.75,
    ransac_reproj_px: float = 5.0,
    workers: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Geometrically verify every candidate pair (columns ``image_a``, ``image_b``, ...).

    ORB features are computed once per image, then every pair is matched. Returns the input
    pairs with ``inliers`` and ``verified`` (``inliers >= min_inliers``) columns added, in
    the input order. OpenCV releases the GIL, so ``workers`` threads run in parallel.
    """
    out = pairs.reset_index(drop=True).copy()
    if out.empty:
        return out.assign(inliers=pd.Series(dtype=int), verified=pd.Series(dtype=bool))
    ids = sorted(set(out["image_a"]) | set(out["image_b"]))

    def _features(image_id: str) -> OrbFeatures:
        return orb_features(path_of(image_id), max_side=max_side, n_features=n_features)

    def _match(job: tuple[str, str]) -> int:
        return match_inliers(
            features[job[0]], features[job[1]], ratio=ratio, ransac_reproj_px=ransac_reproj_px
        )

    jobs = list(zip(out["image_a"].astype(str), out["image_b"].astype(str), strict=True))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        feats = tqdm(pool.map(_features, ids), total=len(ids), desc="orb", disable=not progress)
        features = dict(zip(ids, feats, strict=True))
        inliers = list(
            tqdm(pool.map(_match, jobs), total=len(jobs), desc="match", disable=not progress)
        )
    out["inliers"] = np.asarray(inliers, dtype=int)
    out["verified"] = out["inliers"] >= min_inliers
    return out


def geometric_check(
    pairs: pd.DataFrame,
    path_of: Callable[[str], Path],
    *,
    per_distance: int = 200,
    n_random: int = 300,
    seed: int = 0,
    image_ids: Sequence[str] | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Geometric verification of sampled near-duplicate pairs plus a random-pair baseline.

    Samples up to ``per_distance`` pairs for each pHash distance in ``pairs`` (columns
    ``image_a``, ``image_b``, ``distance``) and ``n_random`` random pairs drawn from
    ``image_ids`` (labelled ``distance = -1``). Returns one row per pair with its inlier
    count, for comparing each distance band against the random baseline.
    """
    rng = np.random.default_rng(seed)
    jobs: list[tuple[int, str, str]] = []
    for distance in sorted(int(d) for d in pairs["distance"].unique()):
        group = pairs[pairs["distance"] == distance]
        take = group.sample(n=min(per_distance, len(group)), random_state=seed)
        for a, b in zip(take["image_a"], take["image_b"], strict=True):
            jobs.append((distance, str(a), str(b)))
    if image_ids is not None and len(image_ids) > 1:
        ids = np.asarray(image_ids)
        for _ in range(n_random):
            a, b = rng.choice(ids, size=2, replace=False)
            jobs.append((-1, str(a), str(b)))
    rows = [
        {
            "distance": d,
            "image_a": a,
            "image_b": b,
            "inliers": geometric_inliers(path_of(a), path_of(b)),
        }
        for d, a, b in tqdm(jobs, desc="geometric", disable=not progress)
    ]
    return pd.DataFrame(rows, columns=["distance", "image_a", "image_b", "inliers"])

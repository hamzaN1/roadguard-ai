"""Leakage-aware, group-level train/val/test splitting.

RDD2022 has no route/survey metadata, so groups are built from proxies:

1. **Sequence blocks** - images in the same subset whose filename index falls in the same
   block of ``sequence_block_size`` consecutive indices (adjacent frames are assumed similar
   until the adjacency analysis shows otherwise).
2. **Exact duplicates** - identical file hashes are forced into one group.
3. **Near duplicates** - pHash pairs within the threshold are forced into one group.

Groups are merged with union-find, then assigned whole to a split, stratified by subset.
Finally an **embargo** purges training images whose index lies within ``embargo`` of a
val/test image in the same subset, which covers adjacent frames that straddle a block
boundary. Purged images are kept in the manifest with ``split = "excluded"``.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

from roadguard.common.config import SPLIT_NAMES, SplitName

EXCLUDED = "excluded"


class UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self._parent: dict[str, str] = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:  # path compression
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic: the lexicographically smaller root wins.
            lo, hi = sorted((ra, rb))
            self._parent[hi] = lo


def assign_groups(
    images: pd.DataFrame,
    block_size: int,
    exact_groups: Iterable[Iterable[str]] = (),
    near_pairs: pd.DataFrame | None = None,
) -> pd.Series:
    """Return a ``group_id`` per image (index aligned with ``images``).

    ``images`` needs ``image_id``, ``subset`` and ``sequence_index`` columns.
    """
    ids = images["image_id"].astype(str).tolist()
    uf = UnionFind(ids)

    block_first: dict[str, str] = {}
    for image_id, subset, seq in zip(ids, images["subset"], images["sequence_index"], strict=True):
        if pd.isna(seq):
            continue
        key = f"{subset}:{int(seq) // block_size}"
        if key in block_first:
            uf.union(block_first[key], image_id)
        else:
            block_first[key] = image_id

    known = set(ids)
    for group in exact_groups:
        members = [m for m in group if m in known]
        for other in members[1:]:
            uf.union(members[0], other)
    if near_pairs is not None:
        for a, b in zip(near_pairs["image_a"], near_pairs["image_b"], strict=True):
            if a in known and b in known:
                uf.union(str(a), str(b))

    return pd.Series([f"g:{uf.find(i)}" for i in ids], index=images.index, name="group_id")


def _stratum_seed(seed: int, stratum: str) -> int:
    return (seed * 1_000_003 + zlib.crc32(stratum.encode("utf-8"))) % (2**32)


def split_groups(
    images: pd.DataFrame,
    ratios: Mapping[SplitName, float],
    seed: int,
    stratify_col: str = "subset",
    forced: Mapping[str, SplitName] | None = None,
) -> pd.Series:
    """Assign each group to a split, per stratum, targeting ``ratios`` by image count.

    Groups are visited in a seeded random order (largest groups first within ties are not
    special-cased) and each goes to the split that is currently least filled relative to its
    target. The result is deterministic for a given seed and input. Groups in ``forced`` go
    to the given split first and count towards its fill.
    """
    forced = forced or {}
    group_sizes = images.groupby("group_id").size()
    group_stratum = images.groupby("group_id")[stratify_col].agg(lambda s: s.mode().iloc[0])
    assignment: dict[str, str] = {}
    for stratum in sorted(group_stratum.unique()):
        gids = sorted(group_stratum[group_stratum == stratum].index)
        rng = np.random.default_rng(_stratum_seed(seed, str(stratum)))
        order = [gids[i] for i in rng.permutation(len(gids))]
        total = int(group_sizes[gids].sum())
        targets = {s: ratios[s] * total for s in SPLIT_NAMES}
        filled = dict.fromkeys(SPLIT_NAMES, 0)
        for gid in gids:
            if gid in forced:
                assignment[gid] = forced[gid]
                filled[forced[gid]] += int(group_sizes[gid])
        for gid in (g for g in order if g not in forced):
            best = min(SPLIT_NAMES, key=lambda s: (filled[s] / targets[s], SPLIT_NAMES.index(s)))
            assignment[gid] = best
            filled[best] += int(group_sizes[gid])
    return images["group_id"].map(assignment).rename("split")


def apply_embargo(manifest: pd.DataFrame, embargo: int) -> pd.DataFrame:
    """Mark training images within ``embargo`` index steps of a val/test image (same subset)
    as excluded. Returns a copy with an ``exclusion_reason`` column."""
    out = manifest.copy()
    out["exclusion_reason"] = ""
    if embargo <= 0:
        return out
    for _, group in out.dropna(subset=["sequence_index"]).groupby("subset"):
        held = group.loc[group["split"].isin(["val", "test"]), "sequence_index"].astype(int)
        if held.empty:
            continue
        held_sorted = np.sort(held.to_numpy())
        train = group[group["split"] == "train"]
        idx = train["sequence_index"].astype(int).to_numpy()
        pos = np.searchsorted(held_sorted, idx)
        left = np.where(
            pos > 0, idx - held_sorted[np.clip(pos - 1, 0, None)], np.iinfo(np.int64).max
        )
        right = np.where(
            pos < len(held_sorted),
            held_sorted[np.clip(pos, None, len(held_sorted) - 1)] - idx,
            np.iinfo(np.int64).max,
        )
        near = np.minimum(left, right) <= embargo
        rows = train.index[near]
        out.loc[rows, "split"] = EXCLUDED
        out.loc[rows, "exclusion_reason"] = f"embargo<={embargo} from val/test"
    return out


def oversize_groups(images: pd.DataFrame, max_group_fraction: float) -> pd.DataFrame:
    """Groups holding more than ``max_group_fraction`` of their subset's images."""
    sizes = images.groupby(["subset", "group_id"]).size().rename("images").reset_index()
    sizes["fraction"] = sizes["images"] / sizes["subset"].map(images["subset"].value_counts())
    big = sizes[sizes["fraction"] > max_group_fraction]
    return big.sort_values(["subset", "images"], ascending=[True, False]).reset_index(drop=True)


class GroupSizeError(ValueError):
    """A group is so large that a group-level split cannot honour the target ratios."""


def group_size_report(grouped: pd.DataFrame) -> pd.DataFrame:
    """Per subset: images, groups, largest group and its share of the subset."""
    sizes = grouped.groupby(["subset", "group_id"]).size().rename("size").reset_index()
    report = sizes.groupby("subset").agg(
        images=("size", "sum"), groups=("size", "count"), largest_group=("size", "max")
    )
    report["largest_fraction"] = report["largest_group"] / report["images"]
    return pd.DataFrame(report.reset_index())


def grouping_diagnostics(
    hashes: pd.DataFrame,
    pairs: pd.DataFrame,
    block_size: int,
    thresholds: Iterable[int],
) -> pd.DataFrame:
    """Group statistics for each candidate pHash threshold at a fixed block size.

    This is the evidence for choosing ``phash_hamming_threshold``: union-find is transitive,
    so a loose threshold can chain visually similar scenes into a few huge groups.
    """
    from roadguard.data.dedup import exact_duplicate_groups

    base = hashes.sort_values("image_id").reset_index(drop=True)
    exact = exact_duplicate_groups(base)
    frames = []
    for threshold in sorted(set(thresholds)):
        used = pairs[pairs["distance"] <= threshold]
        grouped = base.assign(group_id=assign_groups(base, block_size, exact, used))
        report = group_size_report(grouped)
        report.insert(0, "phash_threshold", threshold)
        report.insert(1, "block_size", block_size)
        report["pairs_used"] = len(used)
        frames.append(report)
    return pd.concat(frames, ignore_index=True)


def build_split_manifest(
    hashes: pd.DataFrame,
    *,
    ratios: Mapping[SplitName, float],
    seed: int,
    block_size: int,
    embargo: int,
    near_pairs: pd.DataFrame | None,
    max_group_fraction: float | None = None,
    oversize_policy: Literal["fail", "train"] = "fail",
) -> pd.DataFrame:
    """Full pipeline: groups -> size check -> group-level split -> embargo.

    Sorted by ``image_id``. A group larger than ``max_group_fraction`` of its subset raises
    :class:`GroupSizeError` (``oversize_policy="fail"``) or is assigned to train
    (``"train"``), so that no single scene cluster dominates a validation or test set.
    """
    from roadguard.data.dedup import exact_duplicate_groups

    base = hashes.sort_values("image_id").reset_index(drop=True)
    base["group_id"] = assign_groups(base, block_size, exact_duplicate_groups(base), near_pairs)
    forced: dict[str, SplitName] = {}
    if max_group_fraction is not None and oversize_policy == "train":
        forced = dict.fromkeys(oversize_groups(base, max_group_fraction)["group_id"], "train")
    elif max_group_fraction is not None:
        report = group_size_report(base)
        too_big = report[report["largest_fraction"] > max_group_fraction]
        if not too_big.empty:
            details = "; ".join(
                f"{r.subset}: largest group {r.largest_group}/{r.images} ({r.largest_fraction:.1%})"
                for r in too_big.itertuples(index=False)
            )
            raise GroupSizeError(
                f"Groups exceed max_group_fraction={max_group_fraction}: {details}. "
                "Lower phash_hamming_threshold or sequence_block_size (see grouping diagnostics)."
            )
    base["split"] = split_groups(base, ratios, seed, forced=forced)
    manifest = apply_embargo(base, embargo)
    columns = [
        "image_id",
        "subset",
        "sequence_index",
        "group_id",
        "split",
        "exclusion_reason",
        "sha256",
    ]
    manifest["sequence_index"] = manifest["sequence_index"].astype("Int64")
    return manifest[columns]


def check_isolation(manifest: pd.DataFrame, near_pairs: pd.DataFrame | None = None) -> list[str]:
    """Return human-readable leakage violations (empty list = clean)."""
    active = manifest[manifest["split"].isin(SPLIT_NAMES)]
    violations: list[str] = []
    for column in ("group_id", "sha256"):
        spread = active.groupby(column)["split"].nunique()
        for key in spread[spread > 1].index:
            violations.append(f"{column} {key} spans multiple splits")
    if near_pairs is not None and not near_pairs.empty:
        split_of = dict(zip(active["image_id"], active["split"], strict=True))
        for a, b, d in near_pairs[["image_a", "image_b", "distance"]].itertuples(index=False):
            sa, sb = split_of.get(a), split_of.get(b)
            if sa and sb and sa != sb:
                violations.append(f"near-duplicate pair {a}/{b} (d={d}) spans {sa}/{sb}")
    return violations


INLIER_BANDS = ((0, 4), (5, 9), (10, 14))


def cross_split_report(manifest: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """Residual-risk report: candidate pairs whose images ended up in different splits.

    ``candidates`` holds every candidate pair with its ``inliers`` (verified or not). Rows
    are counted per subset and inlier band. Verified pairs never cross splits
    (``check_isolation`` enforces that), so the bands show how close the remaining
    cross-split candidates came to being grouped.
    """
    active = manifest[manifest["split"].isin(SPLIT_NAMES)]
    split_of = dict(zip(active["image_id"], active["split"], strict=True))
    subset_of = dict(zip(active["image_id"], active["subset"], strict=True))
    sa = candidates["image_a"].map(split_of)
    sb = candidates["image_b"].map(split_of)
    crossing = candidates[sa.notna() & sb.notna() & (sa != sb)]
    rows = []
    for subset in sorted(set(subset_of.values())):
        in_subset = crossing[crossing["image_a"].map(subset_of) == subset]
        row: dict[str, Any] = {"subset": subset, "cross_split_candidates": len(in_subset)}
        for low, high in INLIER_BANDS:
            row[f"inliers_{low}_{high}"] = int(in_subset["inliers"].between(low, high).sum())
        row["inliers_15_plus"] = int((in_subset["inliers"] >= 15).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def split_summary(
    manifest: pd.DataFrame, ratios: Mapping[SplitName, float] | None = None
) -> pd.DataFrame:
    """Counts per subset and split, plus achieved fractions (of each subset's images)
    and, if ``ratios`` is given, the target fractions alongside."""
    table: Any = manifest.pivot_table(
        index="subset", columns="split", values="image_id", aggfunc="count", fill_value=0
    )
    table = table.reindex(columns=[*SPLIT_NAMES, EXCLUDED], fill_value=0)
    totals = table.sum(axis=1)
    for split in SPLIT_NAMES:
        table[f"frac_{split}"] = (table[split] / totals).round(4)
        if ratios is not None:
            table[f"target_{split}"] = ratios[split]
    table[f"frac_{EXCLUDED}"] = (table[EXCLUDED] / totals).round(4)
    table.columns.name = None
    return pd.DataFrame(table.reset_index())

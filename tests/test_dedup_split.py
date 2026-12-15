from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from roadguard.data.dedup import (
    adjacency_profile,
    exact_duplicate_groups,
    geometric_check,
    geometric_inliers,
    near_duplicate_pairs,
    popcount64,
    suggest_block_size,
)
from roadguard.data.manifest import ManifestIntegrityError, load_manifest, write_manifest
from roadguard.data.split import (
    EXCLUDED,
    GroupSizeError,
    UnionFind,
    apply_embargo,
    assign_groups,
    build_split_manifest,
    check_isolation,
    grouping_diagnostics,
    split_summary,
)

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


def test_popcount_matches_python() -> None:
    rng = np.random.default_rng(0)
    values = rng.integers(0, 2**63, 200, dtype=np.int64).astype(np.uint64) * np.uint64(
        2
    ) + np.uint64(1)
    expected = [bin(int(v)).count("1") for v in values]
    assert popcount64(values).tolist() == expected


def _hashes(phashes: dict[str, str], subset: str = "S") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": list(phashes),
            "subset": subset,
            "sequence_index": [int(k.split("_")[-1]) for k in phashes],
            "sha256": [f"sha-{k}" for k in phashes],
            "phash": list(phashes.values()),
        }
    )


def test_near_duplicate_pairs_threshold() -> None:
    df = _hashes({"S_0": "0000000000000000", "S_1": "0000000000000007", "S_2": "ffffffffffffffff"})
    pairs = near_duplicate_pairs(df, threshold=3)
    assert pairs[["image_a", "image_b", "distance"]].values.tolist() == [["S_0", "S_1", 3]]
    assert near_duplicate_pairs(df, threshold=2).empty


def test_near_duplicate_scope_subset_vs_global() -> None:
    df = pd.concat(
        [_hashes({"A_0": "00000000000000ff"}, "A"), _hashes({"B_0": "00000000000000ff"}, "B")]
    )
    assert near_duplicate_pairs(df, 0, scope="subset").empty
    assert len(near_duplicate_pairs(df, 0, scope="global")) == 1


def test_near_duplicate_chunking_consistent() -> None:
    rng = np.random.default_rng(1)
    ids = {f"S_{i}": f"{int(v):016x}" for i, v in enumerate(rng.integers(0, 2**62, 300))}
    df = _hashes(ids)
    a = near_duplicate_pairs(df, 20, chunk=7)
    b = near_duplicate_pairs(df, 20, chunk=1024)
    assert (
        a.sort_values(["image_a", "image_b"]).values.tolist()
        == b.sort_values(["image_a", "image_b"]).values.tolist()
    )


def test_exact_duplicate_groups() -> None:
    df = _hashes({"S_0": "0", "S_1": "1", "S_2": "2"})
    df.loc[2, "sha256"] = df.loc[0, "sha256"]
    assert exact_duplicate_groups(df) == [["S_0", "S_2"]]


def test_adjacency_profile_detects_sequence_similarity() -> None:
    # Adjacent indices share most bits; far-apart indices are unrelated.
    rng = np.random.default_rng(2)
    base = int(rng.integers(0, 2**62))
    phashes = {}
    current = base
    for i in range(400):
        if i % 50 == 0:
            current = int(rng.integers(0, 2**62))  # new "scene" every 50 frames
        current ^= 1 << int(rng.integers(0, 64))  # one bit flips per frame
        phashes[f"S_{i}"] = f"{current:016x}"
    profile = adjacency_profile(_hashes(phashes), lags=(1, 2, 100), n_random=2000, seed=0)
    lag1 = profile[(profile["lag"] == 1)]["median"].iloc[0]
    rand = profile[(profile["lag"] == -1)]["median"].iloc[0]
    assert lag1 < 5 < rand
    suggestion = suggest_block_size(profile)
    assert suggestion["S"] == 100


def test_union_find_deterministic_root() -> None:
    uf = UnionFind(["c", "a", "b"])
    uf.union("c", "b")
    uf.union("b", "a")
    assert {uf.find(x) for x in "abc"} == {"a"}


def test_assign_groups_blocks_and_duplicates() -> None:
    df = _hashes({f"S_{i}": "0" for i in range(10)})
    pairs = pd.DataFrame({"image_a": ["S_0"], "image_b": ["S_9"], "distance": [1]})
    groups = assign_groups(df, block_size=3, exact_groups=[["S_4", "S_7"]], near_pairs=pairs)
    g = dict(zip(df["image_id"], groups, strict=True))
    assert g["S_0"] == g["S_1"] == g["S_2"] == g["S_9"]  # block 0 + near pair to S_9
    assert g["S_0"] != g["S_3"]
    assert (
        g["S_4"] == g["S_7"] == g["S_6"] == g["S_8"] == g["S_3"] == g["S_5"]
    )  # blocks 1, 2 joined by exact dup


def _synthetic(n_per_subset: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frames = []
    for subset in ("A", "B"):
        idx = np.sort(rng.choice(n_per_subset * 2, n_per_subset, replace=False))
        frames.append(
            pd.DataFrame(
                {
                    "image_id": [f"{subset}_{i:06d}" for i in idx],
                    "subset": subset,
                    "sequence_index": idx,
                    "sha256": [f"{subset}{i}" for i in idx],
                    "phash": [f"{int(v):016x}" for v in rng.integers(0, 2**62, n_per_subset)],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_split_ratios_isolation_and_determinism() -> None:
    hashes = _synthetic()
    kwargs = dict(ratios=RATIOS, seed=7, block_size=10, embargo=0, near_pairs=None)
    m1 = build_split_manifest(hashes, **kwargs)  # type: ignore[arg-type]
    m2 = build_split_manifest(hashes.sample(frac=1, random_state=0), **kwargs)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(m1, m2)  # input order does not matter
    assert check_isolation(m1) == []
    for subset, group in m1.groupby("subset"):
        frac = group["split"].value_counts(normalize=True)
        for split, target in RATIOS.items():
            assert abs(frac[split] - target) < 0.03, (subset, split, frac[split])
    m3 = build_split_manifest(hashes, **{**kwargs, "seed": 8})  # type: ignore[arg-type]
    assert not m1["split"].equals(m3["split"])


def test_embargo_purges_adjacent_train_images() -> None:
    df = pd.DataFrame(
        {
            "image_id": [f"S_{i}" for i in range(10)],
            "subset": "S",
            "sequence_index": range(10),
            "split": ["train"] * 4 + ["test"] + ["train"] * 5,
        }
    )
    out = apply_embargo(df, embargo=2)
    excluded = out.loc[out["split"] == EXCLUDED, "image_id"].tolist()
    assert excluded == ["S_2", "S_3", "S_5", "S_6"]
    assert out.loc[out["image_id"] == "S_4", "split"].item() == "test"
    assert apply_embargo(df, 0)["split"].tolist() == df["split"].tolist()


def test_check_isolation_reports_violations() -> None:
    m = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d"],
            "group_id": ["g1", "g1", "g2", "g3"],
            "sha256": ["x", "y", "z", "z"],
            "split": ["train", "test", "val", "train"],
        }
    )
    pairs = pd.DataFrame({"image_a": ["a"], "image_b": ["c"], "distance": [2]})
    violations = check_isolation(m, pairs)
    assert any("group_id g1" in v for v in violations)
    assert any("sha256 z" in v for v in violations)
    assert any("near-duplicate pair a/c" in v for v in violations)


def test_excluded_rows_do_not_count_as_leakage() -> None:
    m = pd.DataFrame(
        {
            "image_id": ["a", "b"],
            "group_id": ["g", "g"],
            "sha256": ["x", "y"],
            "split": ["test", EXCLUDED],
        }
    )
    assert check_isolation(m) == []


def test_manifest_write_is_byte_stable_and_tamper_evident(tmp_path: Path) -> None:
    hashes = _synthetic(200)
    kwargs = dict(ratios=RATIOS, seed=1, block_size=5, embargo=1, near_pairs=None)
    p1 = write_manifest(build_split_manifest(hashes, **kwargs), tmp_path / "a", {"seed": 1})  # type: ignore[arg-type]
    p2 = write_manifest(build_split_manifest(hashes, **kwargs), tmp_path / "b", {"seed": 1})  # type: ignore[arg-type]
    assert p1.read_bytes() == p2.read_bytes()

    loaded = load_manifest(tmp_path / "a")
    assert len(loaded) == len(hashes)
    assert set(loaded["split"]) <= {"train", "val", "test", EXCLUDED}

    p1.write_text(p1.read_text(encoding="utf-8").replace(",test,", ",train,", 1), encoding="utf-8")
    with pytest.raises(ManifestIntegrityError):
        load_manifest(tmp_path / "a")


def _chain(n: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    """n images in one subset; consecutive images linked by pairs of growing distance."""
    hashes = _hashes({f"S_{i:03d}": f"{i:016x}" for i in range(n)})
    pairs = pd.DataFrame(
        {
            "image_a": [f"S_{i:03d}" for i in range(n - 1)],
            "image_b": [f"S_{i + 1:03d}" for i in range(n - 1)],
            "distance": [i % 10 for i in range(n - 1)],
        }
    )
    return hashes, pairs


def test_grouping_diagnostics_shows_transitive_chaining() -> None:
    hashes, pairs = _chain()
    diag = grouping_diagnostics(hashes, pairs, block_size=1, thresholds=[0, 5, 9])
    frac = dict(zip(diag["phash_threshold"], diag["largest_fraction"], strict=True))
    assert frac[0] < frac[5] < frac[9]
    assert frac[9] == 1.0  # every link used: the whole subset becomes one group
    assert diag.loc[diag["phash_threshold"] == 9, "groups"].item() == 1


def test_group_size_guard_rejects_mega_groups() -> None:
    hashes, pairs = _chain()
    kwargs = dict(ratios=RATIOS, seed=0, block_size=1, embargo=0)
    with pytest.raises(GroupSizeError, match="largest group 100/100"):
        build_split_manifest(hashes, near_pairs=pairs, max_group_fraction=0.1, **kwargs)  # type: ignore[arg-type]
    ok = build_split_manifest(
        hashes,
        near_pairs=pairs[pairs["distance"] == 0],
        max_group_fraction=0.1,
        **kwargs,  # type: ignore[arg-type]
    )
    assert len(ok) == 100


def test_split_summary_reports_achieved_and_target_fractions() -> None:
    manifest = build_split_manifest(
        _synthetic(), ratios=RATIOS, seed=7, block_size=10, embargo=1, near_pairs=None
    )  # type: ignore[arg-type]
    summary = split_summary(manifest, RATIOS).set_index("subset")
    for subset in ("A", "B"):
        row = summary.loc[subset]
        total = row[["train", "val", "test", EXCLUDED]].sum()
        assert total == (manifest["subset"] == subset).sum()
        assert row["target_val"] == 0.15
        assert abs(row["frac_val"] - 0.15) < 0.03


def _scene(seed: int, size: int = 480) -> np.ndarray:
    """Textured synthetic scene: random rectangles and lines give ORB stable corners."""
    import cv2

    rng = np.random.default_rng(seed)
    img = np.full((size, size), 90, dtype=np.uint8)
    for _ in range(120):
        x, y = (int(v) for v in rng.integers(0, size - 20, 2))
        w, h = (int(v) for v in rng.integers(6, 40, 2))
        cv2.rectangle(img, (x, y), (x + w, y + h), int(rng.integers(0, 256)), -1)
    for _ in range(40):
        p0 = tuple(int(v) for v in rng.integers(0, size, 2))
        p1 = tuple(int(v) for v in rng.integers(0, size, 2))
        cv2.line(img, p0, p1, int(rng.integers(0, 256)), 2)
    return img


def test_geometric_inliers_separate_same_scene_from_different(tmp_path: Path) -> None:
    import cv2

    base = _scene(1)
    shifted = np.roll(base, (12, -9), axis=(0, 1))
    brighter = cv2.convertScaleAbs(shifted, alpha=1.1, beta=15)
    paths = {}
    for name, img in {"a": base, "b": brighter, "c": _scene(2)}.items():
        paths[name] = tmp_path / f"{name}.jpg"
        cv2.imwrite(str(paths[name]), img)
    same = geometric_inliers(paths["a"], paths["b"])
    different = geometric_inliers(paths["a"], paths["c"])
    assert same >= 100
    assert different < 25
    assert same > 5 * max(different, 1)


def test_geometric_check_samples_per_distance_and_random(tmp_path: Path) -> None:
    import cv2

    ids = [f"S_{i:06d}" for i in range(6)]
    for i, image_id in enumerate(ids):
        cv2.imwrite(str(tmp_path / f"{image_id}.jpg"), _scene(i, size=240))
    pairs = pd.DataFrame({"image_a": ids[:3], "image_b": ids[3:], "distance": [2, 2, 4]})
    out = geometric_check(
        pairs, lambda i: tmp_path / f"{i}.jpg", per_distance=1, n_random=4, image_ids=ids
    )
    assert out["distance"].value_counts().to_dict() == {2: 1, 4: 1, -1: 4}
    assert (out["inliers"] >= 0).all()
    again = geometric_check(
        pairs, lambda i: tmp_path / f"{i}.jpg", per_distance=1, n_random=4, image_ids=ids
    )
    pd.testing.assert_frame_equal(out, again)


def test_verify_pairs_marks_same_scene_and_is_thread_safe(tmp_path: Path) -> None:
    import cv2

    from roadguard.data.dedup import verify_pairs

    images = {
        "S_000000": _scene(1),
        "S_000001": cv2.convertScaleAbs(np.roll(_scene(1), (8, 5), axis=(0, 1)), beta=10),
        "S_000002": _scene(2),
        "S_000003": _scene(3),
    }
    for image_id, img in images.items():
        cv2.imwrite(str(tmp_path / f"{image_id}.jpg"), img)
    pairs = pd.DataFrame(
        {
            "image_a": ["S_000000", "S_000000", "S_000002"],
            "image_b": ["S_000001", "S_000002", "S_000003"],
            "distance": [4, 10, 12],
        }
    )
    one = verify_pairs(pairs, lambda i: tmp_path / f"{i}.jpg", min_inliers=15)
    assert one["verified"].tolist() == [True, False, False]
    assert list(one.columns) == ["image_a", "image_b", "distance", "inliers", "verified"]
    two = verify_pairs(pairs, lambda i: tmp_path / f"{i}.jpg", min_inliers=15, workers=3)
    pd.testing.assert_frame_equal(one, two)
    empty = verify_pairs(pairs.iloc[:0], lambda i: tmp_path / f"{i}.jpg")
    assert empty.empty and {"inliers", "verified"} <= set(empty.columns)


def test_reduced_decode_keeps_requested_size(tmp_path: Path) -> None:
    import cv2

    from roadguard.data.dedup import _load_gray

    path = tmp_path / "wide.jpg"
    cv2.imwrite(str(path), np.tile(_scene(4, size=400), (2, 5)))  # 800 x 2000
    assert max(_load_gray(path, 640).shape) == 640
    assert max(_load_gray(path, 4000).shape) == 2000


def test_cross_split_report_counts_bands() -> None:
    from roadguard.data.split import cross_split_report

    manifest = pd.DataFrame(
        {
            "image_id": ["A_1", "A_2", "A_3", "A_4", "B_1", "B_2"],
            "subset": ["A", "A", "A", "A", "B", "B"],
            "split": ["train", "val", "train", "excluded", "test", "train"],
        }
    )
    candidates = pd.DataFrame(
        {
            "image_a": ["A_1", "A_1", "A_2", "B_1"],
            "image_b": ["A_2", "A_3", "A_4", "B_2"],
            "inliers": [12, 50, 3, 7],
        }
    )
    report = cross_split_report(manifest, candidates).set_index("subset")
    # A_1/A_2 crosses (12 inliers); A_1/A_3 same split; A_2/A_4 involves an excluded image.
    assert report.loc["A", "cross_split_candidates"] == 1
    assert report.loc["A", "inliers_10_14"] == 1
    assert report.loc["B", "inliers_5_9"] == 1
    assert report["inliers_15_plus"].sum() == 0


def test_oversize_policy_train_forces_big_groups_into_train() -> None:
    from roadguard.data.split import oversize_groups

    hashes = _synthetic(200)
    first = hashes[hashes["subset"] == hashes["subset"].iloc[0]]
    big = first["image_id"].iloc[:20].tolist()  # 10 % of the subset
    pairs = pd.DataFrame({"image_a": big[:-1], "image_b": big[1:], "distance": [2] * 19})
    kwargs = {"ratios": RATIOS, "seed": 7, "block_size": 1, "embargo": 0, "near_pairs": pairs}
    with pytest.raises(GroupSizeError):
        build_split_manifest(hashes, max_group_fraction=0.05, **kwargs)
    manifest = build_split_manifest(
        hashes, max_group_fraction=0.05, oversize_policy="train", **kwargs
    )
    assert set(manifest.loc[manifest["image_id"].isin(big), "split"]) == {"train"}
    assert len(oversize_groups(manifest, 0.05)) == 1
    assert check_isolation(manifest, pairs) == []
    fractions = manifest[manifest["subset"] == first["subset"].iloc[0]]["split"].value_counts(
        normalize=True
    )
    assert abs(fractions["train"] - 0.70) < 0.05  # forced group counts towards train's target

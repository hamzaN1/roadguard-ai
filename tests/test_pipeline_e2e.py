"""End-to-end: synthetic VOC dataset -> audit -> hash -> split -> convert -> validate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from roadguard.cli import main as cli_main
from roadguard.common.config import DatasetConfig, PathsConfig
from roadguard.data.classes import UnknownLabelError
from roadguard.data.manifest import load_manifest
from roadguard.data.pipeline import (
    Context,
    load_hashes,
    run_adjacency,
    run_audit,
    run_convert,
    run_hashing,
    run_split,
    run_validate,
)
from roadguard.data.split import check_isolation
from tests.conftest import MiniDataset, dataset_config_dict


def _ctx(cfg: DatasetConfig, paths: PathsConfig, tmp_path: Path) -> Context:
    return Context(cfg=cfg, paths=paths, out_dir=tmp_path / "out")


def test_full_pipeline(
    dataset_cfg: DatasetConfig, paths_cfg: PathsConfig, mini_dataset: MiniDataset, tmp_path: Path
) -> None:
    ctx = _ctx(dataset_cfg, paths_cfg, tmp_path)

    audit = run_audit(ctx, decode_images=True, samples_per_subset=1)
    assert len(audit.images) == 34  # 20 Japan + 10 India + 4 China_Drone (audited, not used)
    assert set(audit.boxes["label"]) == {"D00", "D10", "D20", "D40", "D43"}
    assert (audit.issues["issue"] == "out_of_bounds_box").sum() == 1
    assert audit.images["readable"].all()
    label_set = pd.read_csv(ctx.out_dir / "audit" / "label_set.csv")
    assert not label_set.loc[label_set["label"] == "D43", "kept"].item()
    assert "D43" in (ctx.out_dir / "audit" / "audit.md").read_text(encoding="utf-8")
    assert list((ctx.out_dir / "audit" / "samples").glob("*.jpg"))

    hashes = run_hashing(ctx)
    assert len(hashes) == 30  # China_Drone excluded from baseline
    summary = run_adjacency(ctx, hashes)
    assert summary["exact_duplicate_groups"] == 1
    pairs = pd.read_csv(ctx.out_dir / "hashes" / "near_duplicate_pairs.csv")
    pair_set = {frozenset(p) for p in zip(pairs["image_a"], pairs["image_b"], strict=True)}
    assert frozenset({"Japan_000000", "Japan_000019"}) in pair_set
    assert frozenset({"India_000001", "India_000013"}) in pair_set

    manifest = run_split(ctx, load_hashes(ctx))
    assert check_isolation(manifest, pairs) == []
    split_of = dict(zip(manifest["image_id"], manifest["group_id"], strict=True))
    assert split_of["Japan_000000"] == split_of["Japan_000019"]
    assert split_of["India_000001"] == split_of["India_000013"]
    assert json.loads((ctx.out_dir / "splits" / "leakage.json").read_text())["count"] == 0

    report = run_convert(ctx)
    assert report["total"]["dropped_per_label"] == {"D43": 1}
    assert report["total"]["background_images"] == 1
    assert report["total"]["clipped_boxes"] == 1
    label = mini_dataset.dataset_root / "Japan" / "train" / "labels" / "Japan_000004.txt"
    assert label.is_file() and label.read_text(encoding="utf-8") == ""

    data_yaml = yaml.safe_load((ctx.out_dir / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"] == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    listed = sum(
        len(Path(data_yaml[s]).read_text(encoding="utf-8").splitlines())
        for s in ("train", "val", "test")
    )
    active = load_manifest(ctx.out_dir / "splits")
    assert listed == int(active["split"].isin(["train", "val", "test"]).sum())

    validation = run_validate(ctx)
    assert validation["issues"] == 0 and validation["checked_label_files"] == listed


def test_split_is_reproducible(
    dataset_cfg: DatasetConfig, paths_cfg: PathsConfig, tmp_path: Path
) -> None:
    a = _ctx(dataset_cfg, paths_cfg, tmp_path / "a")
    b = _ctx(dataset_cfg, paths_cfg, tmp_path / "b")
    for ctx in (a, b):
        hashes = run_hashing(ctx)
        run_adjacency(ctx, hashes)
        run_split(ctx, hashes)
    assert (a.out_dir / "splits" / "manifest.csv").read_bytes() == (
        b.out_dir / "splits" / "manifest.csv"
    ).read_bytes()


def test_unknown_label_blocks_conversion(paths_cfg: PathsConfig, tmp_path: Path) -> None:
    raw = dataset_config_dict()
    raw["classes"]["drop_labels"] = []  # D43 is now neither kept nor dropped
    ctx = _ctx(DatasetConfig.model_validate(raw), paths_cfg, tmp_path)
    hashes = run_hashing(ctx)
    run_adjacency(ctx, hashes)
    run_split(ctx, hashes)
    with pytest.raises(UnknownLabelError, match="D43"):
        run_convert(ctx)


def test_validate_detects_corrupted_label(
    dataset_cfg: DatasetConfig, paths_cfg: PathsConfig, mini_dataset: MiniDataset, tmp_path: Path
) -> None:
    from roadguard.data.pipeline import LabelValidationError

    ctx = _ctx(dataset_cfg, paths_cfg, tmp_path)
    hashes = run_hashing(ctx)
    run_adjacency(ctx, hashes)
    run_split(ctx, hashes)
    run_convert(ctx)
    first = Path((ctx.out_dir / "yolo" / "train.txt").read_text(encoding="utf-8").splitlines()[0])
    label = first.parent.parent / "labels" / (first.stem + ".txt")
    label.write_text("9 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    with pytest.raises(LabelValidationError):
        run_validate(ctx)


def test_cli_audit_and_missing_dataset(
    mini_dataset: MiniDataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = tmp_path / "dataset.yaml"
    cfg_path.write_text(yaml.safe_dump(dataset_config_dict()), encoding="utf-8")
    paths_path = tmp_path / "paths.yaml"
    paths_path.write_text(
        "data_root: ${ROADGUARD_DATA_ROOT}\nartifact_root: art\n", encoding="utf-8"
    )

    monkeypatch.setenv("ROADGUARD_DATA_ROOT", str(mini_dataset.data_root))
    monkeypatch.chdir(tmp_path)
    assert cli_main(["audit", "--dataset-config", str(cfg_path), "--paths", str(paths_path)]) == 0
    assert (tmp_path / "art" / "datasets" / "rdd2022" / "audit" / "audit.md").is_file()

    monkeypatch.setenv("ROADGUARD_DATA_ROOT", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="No dataset root"):
        cli_main(["audit", "--dataset-config", str(cfg_path), "--paths", str(paths_path)])


def test_split_uses_pairs_filtered_to_current_threshold(
    paths_cfg: PathsConfig, tmp_path: Path
) -> None:
    from roadguard.data.pipeline import StaleArtifactError, load_split_pairs

    hashed = _ctx(
        DatasetConfig.model_validate(dataset_config_dict(phash_hamming_threshold=6)),
        paths_cfg,
        tmp_path,
    )
    hashes = run_hashing(hashed)
    run_adjacency(hashed, hashes)  # pairs computed up to the ceiling (12)
    pairs_path = hashed.out_dir / "hashes" / "near_duplicate_pairs.csv"
    fake = pd.DataFrame(
        {"image_a": ["Japan_000001"], "image_b": ["Japan_000010"], "distance": [10]}
    )
    pd.concat([pd.read_csv(pairs_path), fake]).to_csv(pairs_path, index=False)

    # Threshold 6: the distance-10 pair is computed but must not be used.
    used = load_split_pairs(hashed, hashes)
    assert (used["distance"] <= 6).all()
    assert not ((used["image_a"] == "Japan_000001") & (used["image_b"] == "Japan_000010")).any()

    # Threshold 10 (within the recorded ceiling): the pair is used.
    loose = _ctx(
        DatasetConfig.model_validate(dataset_config_dict(phash_hamming_threshold=10)),
        paths_cfg,
        tmp_path,
    )
    assert ((load_split_pairs(loose, hashes)["image_b"]) == "Japan_000010").any()

    # Threshold above the ceiling used at hash time: refuse instead of under-detecting.
    stale = _ctx(
        DatasetConfig.model_validate(
            dataset_config_dict(phash_hamming_threshold=14, phash_inspection_ceiling=16)
        ),
        paths_cfg,
        tmp_path,
    )
    with pytest.raises(StaleArtifactError, match="exceeds the ceiling"):
        run_split(stale, hashes)


def test_hash_stage_writes_grouping_diagnostics(
    dataset_cfg: DatasetConfig, paths_cfg: PathsConfig, tmp_path: Path
) -> None:
    ctx = _ctx(dataset_cfg, paths_cfg, tmp_path)
    summary = run_adjacency(ctx, run_hashing(ctx))
    diag = pd.read_csv(ctx.out_dir / "hashes" / "grouping_diagnostics.csv")
    assert {0, 6, 12} <= set(diag["phash_threshold"])
    assert set(diag["subset"]) == {"Japan", "India"}
    assert summary["phash_inspection_ceiling"] == 12
    assert 0 < summary["largest_group_fraction_at_configured_settings"] <= 1


def _fake_verifier(calls: list[int]) -> Any:
    """Stand-in for verify_pairs: verifies a pair iff its pHash distance is <= 2."""

    def fake(pairs: pd.DataFrame, path_of: Any, **kwargs: Any) -> pd.DataFrame:
        calls.append(len(pairs))
        for image_id in [*pairs["image_a"], *pairs["image_b"]]:
            assert path_of(image_id).is_file()
        out = pairs.reset_index(drop=True).copy()
        out["inliers"] = (out["distance"] <= 2).astype(int) * 100
        out["verified"] = out["inliers"] >= kwargs["min_inliers"]
        return out

    return fake


def test_verify_stage_feeds_only_verified_edges_to_split(
    paths_cfg: PathsConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import roadguard.data.pipeline as pipeline

    calls: list[int] = []
    monkeypatch.setattr(pipeline, "verify_pairs", _fake_verifier(calls))
    verification = {"method": "orb_homography", "min_inliers": 15}
    ctx = _ctx(
        DatasetConfig.model_validate(
            dataset_config_dict(
                phash_hamming_threshold=12, near_duplicate_verification=verification
            )
        ),
        paths_cfg,
        tmp_path,
    )
    hashes = run_hashing(ctx)
    run_adjacency(ctx, hashes)
    with pytest.raises(pipeline.StaleArtifactError, match="run `verify` first"):
        run_split(ctx, hashes)

    summary = pipeline.run_verify(ctx, hashes)
    candidates = pipeline.load_candidate_pairs(ctx, hashes)
    assert summary["candidate_pairs"] == len(candidates) == sum(calls)
    edges = pipeline.load_split_pairs(ctx, hashes)
    assert len(edges) == summary["verified_pairs"] == int((candidates["distance"] <= 2).sum())
    assert (edges["distance"] <= 2).all()
    out = ctx.out_dir / "hashes" / "verification"
    assert (out / "grouping_diagnostics_verified.csv").is_file()
    assert (out / "verification_by_distance.csv").is_file()

    manifest = run_split(ctx, hashes)
    assert check_isolation(manifest, edges) == []
    meta = json.loads((ctx.out_dir / "splits" / "manifest_meta.json").read_text())
    assert meta["near_duplicate_verification"]["method"] == "orb_homography"
    report = pd.read_csv(ctx.out_dir / "splits" / "cross_split_candidates.csv")
    assert set(report["subset"]) == {"Japan", "India"}
    assert report["inliers_15_plus"].sum() == 0  # verified pairs never cross splits

    # Resume: finished subsets are not verified again.
    calls.clear()
    pipeline.run_verify(ctx, hashes)
    assert calls == []

    # Changed cutoff: the split refuses the old results; re-running verify reuses the
    # cached inlier counts (nothing is matched again).
    stricter = _ctx(
        DatasetConfig.model_validate(
            dataset_config_dict(
                phash_hamming_threshold=12,
                near_duplicate_verification={**verification, "min_inliers": 200},
            )
        ),
        paths_cfg,
        tmp_path,
    )
    with pytest.raises(pipeline.StaleArtifactError, match="settings changed"):
        run_split(stricter, hashes)
    assert pipeline.run_verify(stricter, hashes)["verified_pairs"] == 0
    assert calls == []

    # Changed matching settings: every pair is matched again.
    resized = _ctx(
        DatasetConfig.model_validate(
            dataset_config_dict(
                phash_hamming_threshold=12,
                near_duplicate_verification={**verification, "max_side": 320},
            )
        ),
        paths_cfg,
        tmp_path,
    )
    pipeline.run_verify(resized, hashes)
    assert sum(calls) == len(candidates)


def test_verify_requires_method(
    dataset_cfg: DatasetConfig, paths_cfg: PathsConfig, tmp_path: Path
) -> None:
    from roadguard.data.pipeline import run_verify

    ctx = _ctx(dataset_cfg, paths_cfg, tmp_path)
    with pytest.raises(ValueError, match="nothing to verify"):
        run_verify(ctx, run_hashing(ctx))


def test_subset_threshold_override(paths_cfg: PathsConfig, tmp_path: Path) -> None:
    from roadguard.data.pipeline import StaleArtifactError, load_candidate_pairs

    base = _ctx(
        DatasetConfig.model_validate(dataset_config_dict(phash_hamming_threshold=6)),
        paths_cfg,
        tmp_path,
    )
    hashes = run_hashing(base)
    run_adjacency(base, hashes)
    pairs_path = base.out_dir / "hashes" / "near_duplicate_pairs.csv"
    fake = pd.DataFrame(
        {
            "image_a": ["Japan_000001", "India_000001"],
            "image_b": ["Japan_000010", "India_000010"],
            "distance": [10, 10],
        }
    )
    pd.concat([pd.read_csv(pairs_path), fake]).to_csv(pairs_path, index=False)

    india_10 = _ctx(
        DatasetConfig.model_validate(
            dataset_config_dict(phash_hamming_threshold=6, phash_subset_thresholds={"India": 10})
        ),
        paths_cfg,
        tmp_path,
    )
    used = load_candidate_pairs(india_10, hashes)
    assert ((used["image_a"] == "India_000001") & (used["image_b"] == "India_000010")).any()
    assert not (used["image_b"] == "Japan_000010").any()  # Japan keeps threshold 6

    above = _ctx(
        DatasetConfig.model_validate(dataset_config_dict(phash_subset_thresholds={"India": 16})),
        paths_cfg,
        tmp_path,
    )
    with pytest.raises(StaleArtifactError, match="India exceeds the ceiling"):
        load_candidate_pairs(above, hashes)
    run_adjacency(above, hashes)  # recomputes India up to 16
    summary = json.loads((above.out_dir / "hashes" / "dedup_summary.json").read_text())
    assert summary["subset_ceilings"] == {"India": 16, "Japan": 12}
    load_candidate_pairs(above, hashes)


def test_verify_reuses_cached_inliers_when_threshold_changes(
    paths_cfg: PathsConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import roadguard.data.pipeline as pipeline

    calls: list[int] = []
    monkeypatch.setattr(pipeline, "verify_pairs", _fake_verifier(calls))
    verification = {"method": "orb_homography", "min_inliers": 15}

    def ctx_for(threshold: int, **overrides: Any) -> Context:
        cfg = dataset_config_dict(
            phash_hamming_threshold=threshold,
            phash_inspection_ceiling=12,
            near_duplicate_verification=verification,
            **overrides,
        )
        return _ctx(DatasetConfig.model_validate(cfg), paths_cfg, tmp_path)

    low = ctx_for(6)
    hashes = run_hashing(low)
    run_adjacency(low, hashes)
    pipeline.run_verify(low, hashes)
    first = sum(calls)
    assert first == len(pipeline.load_candidate_pairs(low, hashes))

    calls.clear()  # raising India's threshold matches only India's new pairs
    india = ctx_for(6, phash_subset_thresholds={"India": 12})
    pipeline.run_verify(india, hashes)
    pool = pipeline.load_candidate_pairs(india, hashes)
    assert sum(calls) == len(pool) - first
    pipeline.load_split_pairs(india, hashes)  # settings match: no StaleArtifactError

    calls.clear()  # lowering it again matches nothing
    pipeline.run_verify(low, hashes)
    assert calls == []


def test_embedding_candidates_join_the_pool(
    paths_cfg: PathsConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    import roadguard.data.pipeline as pipeline

    calls: list[int] = []
    monkeypatch.setattr(pipeline, "verify_pairs", _fake_verifier(calls))

    def fake_embeddings(paths: list[Path], **kwargs: Any) -> Any:
        calls.append(-len(paths))  # negative: embedding calls, not verification
        vec = np.array([[1.0, float(int(p.stem.split("_")[-1]) % 3)] for p in paths])
        return (vec / np.linalg.norm(vec, axis=1, keepdims=True)).astype(np.float32)

    monkeypatch.setattr(pipeline, "compute_embeddings", fake_embeddings)
    cfg = dataset_config_dict(
        phash_hamming_threshold=2,
        phash_inspection_ceiling=2,
        near_duplicate_verification={"method": "orb_homography", "min_inliers": 15},
        embedding_candidates={"method": "knn", "k": 2},
    )
    ctx = _ctx(DatasetConfig.model_validate(cfg), paths_cfg, tmp_path)
    hashes = run_hashing(ctx)
    run_adjacency(ctx, hashes)
    with pytest.raises(pipeline.StaleArtifactError, match="run `embed` first"):
        pipeline.run_verify(ctx, hashes)

    summary = pipeline.run_embed(ctx, hashes)
    assert summary["pairs"] > 0 and sorted(summary["pairs_per_subset"]) == ["India", "Japan"]
    embed_calls = [c for c in calls if c < 0]
    assert -sum(embed_calls) == len(hashes)

    pool = pipeline.candidate_pool(ctx, hashes)
    assert set(pool["source"]) <= {"phash", "embed", "both"} and "embed" in set(pool["source"])
    assert (pool["image_a"].map(lambda i: i.split("_")[0]) == pool["subset"]).all()

    calls.clear()
    pipeline.run_verify(ctx, hashes)
    assert sum(calls) == len(pool)
    manifest = run_split(ctx, hashes)
    edges = pd.read_csv(ctx.out_dir / "splits" / "split_edges.csv")
    assert check_isolation(manifest, edges) == []
    meta = json.loads((ctx.out_dir / "splits" / "manifest_meta.json").read_text())
    assert meta["embedding_candidates"]["k"] == 2 and meta["embedding_pairs_sha256"]

    # Changing k reuses the embeddings but needs `embed` again before verify or split.
    k3 = _ctx(
        DatasetConfig.model_validate(
            {**cfg, "split": {**cfg["split"], "embedding_candidates": {"method": "knn", "k": 3}}}
        ),
        paths_cfg,
        tmp_path,
    )
    with pytest.raises(pipeline.StaleArtifactError, match="Embedding settings changed"):
        run_split(k3, hashes)
    calls.clear()
    pipeline.run_embed(k3, hashes)
    assert calls == []

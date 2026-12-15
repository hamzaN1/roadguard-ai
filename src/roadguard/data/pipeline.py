"""Dataset pipeline stages shared by the CLI and the Colab notebooks.

Output layout under ``<out_dir>`` (default ``<artifact_root>/datasets/<name>``)::

    audit/      images.csv boxes.csv issues.csv + summary CSVs + audit.md (+ samples/, ignored)
    hashes/     hashes.csv near_duplicate_pairs.csv adjacency_profile.csv
                embedding/ (embeddings per subset + embedding_pairs.csv, when enabled)
                verification/ (verified_pairs.csv, the per-subset inlier cache + diagnostics)
    splits/     manifest.csv manifest_meta.json split_summary.csv leakage.json split_edges.csv
    yolo/       train.txt val.txt test.txt data.yaml conversion_stats.json validation.json

YOLO label files are written next to the images (``<subset>/train/labels``), following the
Ultralytics ``images`` -> ``labels`` path convention, so images are never copied.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from roadguard.common.config import SPLIT_NAMES, DatasetConfig, PathsConfig
from roadguard.common.reporting import df_to_markdown, write_csv, write_json
from roadguard.data.audit import AuditResult, audit_records, summarize
from roadguard.data.classes import ClassMapper
from roadguard.data.convert import (
    ConversionStats,
    convert_annotation,
    label_path_for,
    write_yolo_labels,
)
from roadguard.data.dedup import (
    adjacency_profile,
    compute_hashes,
    exact_duplicate_groups,
    near_duplicate_pairs,
    suggest_block_size,
    verify_pairs,
)
from roadguard.data.embed import compute_embeddings, knn_pairs
from roadguard.data.manifest import load_manifest, write_manifest
from roadguard.data.records import ImageRecord, discover_records, find_dataset_root
from roadguard.data.split import (
    build_split_manifest,
    check_isolation,
    cross_split_report,
    grouping_diagnostics,
    oversize_groups,
    split_summary,
)
from roadguard.data.validate import validate_labels
from roadguard.data.voc import parse_voc


class LeakageError(RuntimeError):
    pass


class LabelValidationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Context:
    cfg: DatasetConfig
    paths: PathsConfig
    out_dir: Path
    progress: bool = False

    @property
    def dataset_root(self) -> Path:
        all_subsets = (*self.cfg.subsets.include, *self.cfg.subsets.exclude)
        return find_dataset_root(self.paths.data_root, self.cfg.layout, all_subsets)

    def records(self, include_excluded: bool = False) -> list[ImageRecord]:
        subsets = list(self.cfg.subsets.include)
        if include_excluded:
            subsets += list(self.cfg.subsets.exclude)
        found = discover_records(self.dataset_root, subsets, self.cfg.layout)
        if found.missing_subsets:
            raise FileNotFoundError(f"Subsets not found on disk: {list(found.missing_subsets)}")
        return list(found.records)


# --------------------------------------------------------------------------- audit
def run_audit(
    ctx: Context, *, decode_images: bool = False, samples_per_subset: int = 0
) -> AuditResult:
    """Audit every subset (included and excluded) and write the audit report."""
    out = ctx.out_dir / "audit"
    discovery = discover_records(
        ctx.dataset_root,
        [*ctx.cfg.subsets.include, *ctx.cfg.subsets.exclude],
        ctx.cfg.layout,
    )
    result = audit_records(discovery.records, decode_images=decode_images, progress=ctx.progress)
    write_csv(out / "images.csv", result.images)
    write_csv(out / "boxes.csv", result.boxes)
    write_csv(out / "issues.csv", result.issues)
    tables = summarize(result, ctx.cfg.classes.names.values())
    for name, table in tables.items():
        write_csv(out / f"{name}.csv", table)
    write_json(
        out / "discovery.json",
        {
            "dataset_root": str(ctx.dataset_root),
            "records": len(discovery.records),
            "orphan_xmls": [str(p) for p in discovery.orphan_xmls],
            "missing_subsets": list(discovery.missing_subsets),
            "decode_images": decode_images,
        },
    )
    _write_audit_markdown(out / "audit.md", ctx, tables, discovery.orphan_xmls, decode_images)
    if samples_per_subset > 0:
        from roadguard.data.visualize import render_samples

        render_samples(
            discovery.records, result.boxes, out / "samples", samples_per_subset, ctx.cfg.split.seed
        )
    return result


def _write_audit_markdown(
    path: Path,
    ctx: Context,
    tables: dict[str, pd.DataFrame],
    orphans: tuple[Path, ...],
    decode_images: bool,
) -> None:
    kept = ", ".join(f"{i}={n}" for i, n in ctx.cfg.classes.names.items())
    label_set = tables["label_set"]
    unmapped = (
        sorted(set(label_set.loc[~label_set["kept"], "label"]) - set(ctx.cfg.classes.drop_labels))
        if not label_set.empty
        else []
    )
    lines = [
        f"# Dataset audit: {ctx.cfg.name}",
        "",
        "_Generated by `roadguard audit` from the extracted archive. Every figure below is "
        "taken from the CSV files in this folder._",
        "",
        f"- Source DOI: `{ctx.cfg.source.doi}`; archive md5 `{ctx.cfg.source.archive_md5}`",
        f"- Config fingerprint: `{ctx.cfg.fingerprint()}`",
        f"- Full image decode check: {'yes' if decode_images else 'no (header + verify only)'}",
        f"- Kept classes: {kept}",
        f"- Subsets included in baseline: {', '.join(ctx.cfg.subsets.include)}; "
        f"excluded: {', '.join(ctx.cfg.subsets.exclude) or 'none'}",
        f"- Orphan XML files (no matching image): {len(orphans)}",
        "",
        "## Images per subset",
        "",
        df_to_markdown(tables["per_subset"]),
        "## Label set (all labels observed)",
        "",
        df_to_markdown(label_set),
        f"**Labels neither kept nor listed in `drop_labels`:** {unmapped or 'none'}"
        + (
            "  \n→ conversion will refuse to run until these are mapped or dropped explicitly."
            if unmapped
            else ""
        ),
        "",
        "## Instances per subset and label",
        "",
        df_to_markdown(tables["counts_by_subset_label"]),
        "## Relative box area (box area / image area) per label",
        "",
        df_to_markdown(tables["box_rel_area"]),
        "## Issues",
        "",
        df_to_markdown(tables["issue_counts"]),
        "## Image resolutions",
        "",
        df_to_markdown(tables["resolutions"]),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- hashing
def run_hashing(ctx: Context) -> pd.DataFrame:
    hashes = compute_hashes(ctx.records(), progress=ctx.progress)
    write_csv(ctx.out_dir / "hashes" / "hashes.csv", hashes)
    return hashes


def load_hashes(ctx: Context) -> pd.DataFrame:
    return pd.read_csv(ctx.out_dir / "hashes" / "hashes.csv", dtype={"sequence_index": "Int64"})


class StaleArtifactError(RuntimeError):
    """A stage's inputs were produced with settings incompatible with the current config."""


def run_adjacency(ctx: Context, hashes: pd.DataFrame) -> dict[str, Any]:
    """Adjacency profile, near-duplicate pairs up to the inspection ceiling, and grouping
    diagnostics for each candidate threshold (the evidence for the split settings)."""
    split_cfg = ctx.cfg.split
    out = ctx.out_dir / "hashes"
    profile = adjacency_profile(hashes, seed=split_cfg.seed)
    write_csv(out / "adjacency_profile.csv", profile)
    pairs = _pairs_up_to(ctx, hashes, ceiling=True)
    write_csv(out / "near_duplicate_pairs.csv", pairs)
    thresholds = {*range(0, split_cfg.phash_inspection_ceiling + 1, 2)}
    thresholds |= {split_cfg.phash_hamming_threshold, split_cfg.phash_inspection_ceiling}
    diagnostics = grouping_diagnostics(hashes, pairs, split_cfg.sequence_block_size, thresholds)
    write_csv(out / "grouping_diagnostics.csv", diagnostics)
    at_threshold = diagnostics[diagnostics["phash_threshold"] == split_cfg.phash_hamming_threshold]
    summary = {
        "phash_inspection_ceiling": split_cfg.phash_inspection_ceiling,
        "subset_ceilings": {
            str(s): split_cfg.ceiling_for(str(s)) for s in sorted(hashes["subset"].unique())
        },
        "near_duplicate_scope": split_cfg.near_duplicate_scope,
        "configured_phash_threshold": split_cfg.phash_hamming_threshold,
        "configured_block_size": split_cfg.sequence_block_size,
        "exact_duplicate_groups": len(exact_duplicate_groups(hashes)),
        "near_duplicate_pairs_up_to_ceiling": len(pairs),
        "near_duplicate_distance_histogram": {
            str(k): int(v) for k, v in pairs["distance"].value_counts().sort_index().items()
        },
        "largest_group_fraction_at_configured_settings": float(
            at_threshold["largest_fraction"].max()
        ),
        "suggested_block_size_per_subset": suggest_block_size(profile),
    }
    write_json(out / "dedup_summary.json", summary)
    return summary


def _pairs_up_to(ctx: Context, hashes: pd.DataFrame, *, ceiling: bool) -> pd.DataFrame:
    """pHash pairs up to each subset's ceiling (``ceiling=True``) or threshold."""
    split_cfg = ctx.cfg.split
    if split_cfg.near_duplicate_scope == "global":
        limit = split_cfg.phash_inspection_ceiling if ceiling else split_cfg.phash_hamming_threshold
        return near_duplicate_pairs(hashes, limit, "global")
    frames = []
    for subset, group in hashes.groupby("subset"):
        limit = (
            split_cfg.ceiling_for(str(subset)) if ceiling else split_cfg.threshold_for(str(subset))
        )
        frames.append(near_duplicate_pairs(group, limit, "subset"))
    columns = ["image_a", "image_b", "distance"]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)


def load_candidate_pairs(ctx: Context, hashes: pd.DataFrame) -> pd.DataFrame:
    """pHash near-duplicate pairs within the *current* threshold.

    Pairs saved by the hash stage are reused only if they were computed up to a ceiling
    at least as large as the current threshold (and with the same scope); otherwise this
    refuses rather than silently under-detecting near duplicates.
    """
    split_cfg = ctx.cfg.split
    out = ctx.out_dir / "hashes"
    pairs_path, summary_path = out / "near_duplicate_pairs.csv", out / "dedup_summary.json"
    if not pairs_path.is_file():
        return _pairs_up_to(ctx, hashes, ceiling=False)
    if not summary_path.is_file():
        raise StaleArtifactError(f"{pairs_path} exists without {summary_path}; re-run `hash`.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ceiling = int(summary.get("phash_inspection_ceiling", -1))
    recorded = {str(k): int(v) for k, v in summary.get("subset_ceilings", {}).items()}
    for subset in sorted(hashes["subset"].unique()):
        wanted, had = split_cfg.threshold_for(str(subset)), recorded.get(str(subset), ceiling)
        if wanted > had:
            raise StaleArtifactError(
                f"pHash threshold {wanted} for {subset} exceeds the ceiling ({had}) used when "
                "pairs were computed; re-run `hash` with a higher phash_inspection_ceiling."
            )
    if summary.get("near_duplicate_scope") != split_cfg.near_duplicate_scope:
        raise StaleArtifactError("near_duplicate_scope changed since `hash`; re-run `hash`.")
    pairs = pd.read_csv(pairs_path)
    subset_of = dict(zip(hashes["image_id"], hashes["subset"], strict=True))
    limits = pairs["image_a"].map(lambda i: split_cfg.threshold_for(str(subset_of.get(i, ""))))
    return pairs[pairs["distance"] <= limits].reset_index(drop=True)


# ------------------------------------------------------------------ embedding candidates
def _embedding_settings(ctx: Context) -> dict[str, Any]:
    return ctx.cfg.split.embedding_candidates.model_dump(mode="json")


def run_embed(
    ctx: Context, hashes: pd.DataFrame, *, workers: int = 2, batch_size: int = 32
) -> dict[str, Any]:
    """Embed every image and write each image's ``k`` nearest neighbours within its subset.

    Embeddings are saved per subset (``embeddings.<subset>.npz``) as they finish, so an
    interrupted run resumes; they are discarded if the model or image size changes. Changing
    only ``k`` reuses them.
    """
    settings = _embedding_settings(ctx)
    if settings["method"] == "none":
        raise ValueError("split.embedding_candidates.method is 'none'; nothing to embed")
    out = ctx.out_dir / "hashes" / "embedding"
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / "embedding_cache_meta.json"
    model_keys = {"model": settings["model"], "image_size": settings["image_size"]}
    if cache_path.is_file() and json.loads(cache_path.read_text(encoding="utf-8")) != model_keys:
        for part in out.glob("embeddings.*.npz"):
            part.unlink()
    for stale in (out / "embedding_meta.json", out / "embedding_pairs.csv"):
        stale.unlink(missing_ok=True)
    write_json(cache_path, model_keys)

    paths = {r.image_id: r.image_path for r in ctx.records()}
    ids_all: list[str] = []
    subsets_all: list[str] = []
    vectors = []
    for subset, group in hashes.groupby("subset", sort=True):
        ids = [str(i) for i in group["image_id"]]
        part = out / f"embeddings.{subset}.npz"
        emb = None
        if part.is_file():
            cached = np.load(part, allow_pickle=False)
            if [str(i) for i in cached["image_id"]] == ids:
                emb = cached["embedding"]
        if emb is None:
            emb = compute_embeddings(
                [paths[i] for i in ids],
                model_name=settings["model"],
                image_size=settings["image_size"],
                batch_size=batch_size,
                workers=workers,
                progress=ctx.progress,
            )
            np.savez(part, image_id=np.asarray(ids), embedding=emb)
        ids_all += ids
        subsets_all += [str(subset)] * len(ids)
        vectors.append(emb)
    embeddings = np.concatenate(vectors) if vectors else np.zeros((0, 1), dtype=np.float32)
    pairs = knn_pairs(ids_all, subsets_all, embeddings, k=settings["k"])
    pairs_path = out / "embedding_pairs.csv"
    write_csv(pairs_path, pairs)
    subset_of = dict(zip(ids_all, subsets_all, strict=True))
    summary = {
        "settings": settings,
        "pairs": len(pairs),
        "pairs_per_subset": {
            str(k): int(v) for k, v in pairs["image_a"].map(subset_of).value_counts().items()
        },
        "embedding_pairs_sha256": _sha256(pairs_path),
    }
    write_json(out / "embedding_meta.json", summary)
    return summary


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_embedding_pairs(ctx: Context) -> tuple[pd.DataFrame, str | None]:
    """Embedding candidate pairs and their file's SHA-256 (empty and ``None`` if disabled)."""
    settings = _embedding_settings(ctx)
    if settings["method"] == "none":
        return pd.DataFrame(columns=["image_a", "image_b", "cosine", "rank"]), None
    out = ctx.out_dir / "hashes" / "embedding"
    meta_path, pairs_path = out / "embedding_meta.json", out / "embedding_pairs.csv"
    if not (meta_path.is_file() and pairs_path.is_file()):
        raise StaleArtifactError(f"No embedding pairs in {out}; run `embed` first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("settings") != settings:
        raise StaleArtifactError("Embedding settings changed since `embed`; re-run it.")
    digest = _sha256(pairs_path)
    if digest != meta.get("embedding_pairs_sha256"):
        raise StaleArtifactError(
            f"{pairs_path} does not match embedding_meta.json; re-run `embed`."
        )
    return pd.read_csv(pairs_path), digest


def _pair_key(frame: pd.DataFrame) -> pd.Series:
    """Order-independent key for a pair of image ids."""
    a, b = frame["image_a"].astype(str), frame["image_b"].astype(str)
    return a.where(a < b, b) + "\t" + b.where(a < b, a)


def candidate_pool(ctx: Context, hashes: pd.DataFrame) -> pd.DataFrame:
    """Every candidate pair: pHash pairs within the threshold plus embedding neighbours.

    Columns: ``image_a``, ``image_b``, ``distance`` (pHash), ``source`` (``phash``,
    ``embed`` or ``both``), ``rank`` (embedding neighbour rank, if any) and ``subset``.
    """
    phash = load_candidate_pairs(ctx, hashes).assign(source="phash")
    embedded, _ = load_embedding_pairs(ctx)
    subset_of = dict(zip(hashes["image_id"], hashes["subset"], strict=True))
    if embedded.empty:
        pool = phash.assign(rank=np.nan)
    else:
        phash["key"] = _pair_key(phash)
        embedded = embedded.assign(key=_pair_key(embedded))
        rank_of = dict(zip(embedded["key"], embedded["rank"], strict=True))
        phash["rank"] = phash["key"].map(rank_of)
        phash.loc[phash["rank"].notna(), "source"] = "both"
        extra = embedded[~embedded["key"].isin(set(phash["key"]))]
        value = dict(zip(hashes["image_id"], hashes["phash"], strict=True))
        extra = extra.assign(
            distance=[
                bin(int(str(value[a]), 16) ^ int(str(value[b]), 16)).count("1")
                for a, b in zip(extra["image_a"], extra["image_b"], strict=True)
            ],
            source="embed",
        )
        columns = ["image_a", "image_b", "distance", "source", "rank"]
        pool = pd.concat([phash[columns], extra[columns]], ignore_index=True)
    pool["subset"] = pool["image_a"].map(subset_of)
    return pool.reset_index(drop=True)


# --------------------------------------------------------------------------- verify
_MATCH_KEYS = ("method", "max_side", "n_features", "ratio", "ransac_reproj_px")


def _match_settings(ctx: Context) -> dict[str, Any]:
    """The settings that determine an inlier count (everything except the cutoff)."""
    verification = ctx.cfg.split.near_duplicate_verification.model_dump(mode="json")
    return {k: verification[k] for k in _MATCH_KEYS}


def _verification_settings(ctx: Context, embedding_sha256: str | None) -> dict[str, Any]:
    split_cfg = ctx.cfg.split
    return {
        **split_cfg.near_duplicate_verification.model_dump(mode="json"),
        "near_duplicate_scope": split_cfg.near_duplicate_scope,
        "subset_thresholds": {
            s: split_cfg.threshold_for(s) for s in sorted(ctx.cfg.subsets.include)
        },
        "embedding_candidates": _embedding_settings(ctx),
        "embedding_pairs_sha256": embedding_sha256,
    }


def run_verify(ctx: Context, hashes: pd.DataFrame, *, workers: int = 1) -> dict[str, Any]:
    """Geometrically verify every candidate pair, one subset at a time.

    Inlier counts are cached per pair in ``verified_pairs.<subset>.csv`` and reused as long
    as the matching settings are unchanged, so adding candidates matches only the new pairs,
    and changing a threshold or ``min_inliers`` matches nothing. The cache is written after
    each subset, so an interrupted run resumes.
    """
    verification = ctx.cfg.split.near_duplicate_verification
    if verification.method == "none":
        raise ValueError("split.near_duplicate_verification.method is 'none'; nothing to verify")
    out = ctx.out_dir / "hashes" / "verification"
    out.mkdir(parents=True, exist_ok=True)
    cache_meta, meta_path = out / "inlier_cache_meta.json", out / "verification_meta.json"
    match = _match_settings(ctx)
    old_match: dict[str, Any] | None = None
    if cache_meta.is_file():
        old_match = json.loads(cache_meta.read_text(encoding="utf-8"))
    elif meta_path.is_file():  # results written before the cache existed
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        old_match = {k: old.get(k) for k in _MATCH_KEYS}
    if old_match is not None and old_match != match:
        for part in out.glob("verified_pairs.*.csv"):
            part.unlink()
    for stale in (meta_path, out / "verified_pairs.csv"):
        stale.unlink(missing_ok=True)
    write_json(cache_meta, match)

    candidates = candidate_pool(ctx, hashes)
    _, embedding_sha = load_embedding_pairs(ctx)
    paths = {r.image_id: r.image_path for r in ctx.records()}
    cache_columns = ["image_a", "image_b", "inliers"]
    parts = []
    for subset in sorted(candidates["subset"].dropna().unique()):
        wanted = candidates[candidates["subset"] == subset].assign(key=lambda f: _pair_key(f))
        part_path = out / f"verified_pairs.{subset}.csv"
        cache = (
            pd.read_csv(part_path, usecols=cache_columns)
            if part_path.is_file()
            else pd.DataFrame(columns=cache_columns)
        )
        inliers_of = dict(zip(_pair_key(cache), cache["inliers"], strict=True))
        missing = wanted[~wanted["key"].isin(inliers_of)]
        if not missing.empty:
            result = verify_pairs(
                missing[["image_a", "image_b", "distance"]],
                paths.__getitem__,
                min_inliers=verification.min_inliers,
                max_side=verification.max_side,
                n_features=verification.n_features,
                ratio=verification.ratio,
                ransac_reproj_px=verification.ransac_reproj_px,
                workers=workers,
                progress=ctx.progress,
            )
            cache = pd.concat([cache, result[cache_columns]], ignore_index=True)
            write_csv(part_path, cache)
            inliers_of.update(zip(_pair_key(result), result["inliers"], strict=True))
        parts.append(wanted.assign(inliers=wanted["key"].map(inliers_of)).drop(columns="key"))
    columns = ["image_a", "image_b", "distance", "source", "rank", "subset", "inliers"]
    verified = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    verified["inliers"] = verified["inliers"].astype(int)
    verified["verified"] = verified["inliers"] >= verification.min_inliers
    write_csv(out / "verified_pairs.csv", verified)

    edges = verified[verified["verified"]]
    settings = _verification_settings(ctx, embedding_sha)
    threshold = max(settings["subset_thresholds"].values(), default=0)
    diagnostics = grouping_diagnostics(
        hashes, edges, ctx.cfg.split.sequence_block_size, [threshold]
    )
    write_csv(out / "grouping_diagnostics_verified.csv", diagnostics)
    by_distance = (
        verified.groupby(["subset", "distance"])["verified"]
        .agg(candidates="size", verified="sum")
        .reset_index()
    )
    write_csv(out / "verification_by_distance.csv", by_distance)
    by_source = (
        verified.groupby(["subset", "source"])["verified"]
        .agg(candidates="size", verified="sum")
        .reset_index()
    )
    write_csv(out / "verification_by_source.csv", by_source)
    summary = {
        "settings": settings,
        "candidate_pairs": len(verified),
        "verified_pairs": len(edges),
        "verified_by_source": {
            str(k): int(v) for k, v in edges["source"].value_counts().sort_index().items()
        },
        "largest_group_fraction": float(diagnostics["largest_fraction"].max())
        if not diagnostics.empty
        else 0.0,
    }
    write_json(out / "verification_summary.json", summary)
    write_json(meta_path, settings)
    return summary


def load_split_pairs(ctx: Context, hashes: pd.DataFrame) -> pd.DataFrame:
    """Grouping edges for the split: pHash candidates within the current threshold (plus
    embedding neighbours, if enabled), kept only if geometrically verified when verification
    is enabled."""
    if ctx.cfg.split.near_duplicate_verification.method == "none":
        return load_candidate_pairs(ctx, hashes)
    out = ctx.out_dir / "hashes" / "verification"
    meta_path, pairs_path = out / "verification_meta.json", out / "verified_pairs.csv"
    if not (meta_path.is_file() and pairs_path.is_file()):
        raise StaleArtifactError(f"No verified pairs in {out}; run `verify` first.")
    _, embedding_sha = load_embedding_pairs(ctx)
    recorded = json.loads(meta_path.read_text(encoding="utf-8"))
    if recorded != _verification_settings(ctx, embedding_sha):
        raise StaleArtifactError("Verification settings changed since `verify`; re-run it.")
    verified = pd.read_csv(pairs_path)
    edges = verified[verified["verified"].astype(bool)]
    return edges[["image_a", "image_b", "distance", "source", "inliers"]].reset_index(drop=True)


# --------------------------------------------------------------------------- split
def run_split(ctx: Context, hashes: pd.DataFrame) -> pd.DataFrame:
    split_cfg = ctx.cfg.split
    pairs = load_split_pairs(ctx, hashes)
    manifest = build_split_manifest(
        hashes,
        ratios=split_cfg.ratios,
        seed=split_cfg.seed,
        block_size=split_cfg.sequence_block_size,
        embargo=split_cfg.sequence_embargo,
        near_pairs=pairs,
        max_group_fraction=split_cfg.max_group_fraction,
        oversize_policy=split_cfg.oversize_group_policy,
    )
    violations = check_isolation(manifest, pairs)
    out = ctx.out_dir / "splits"
    write_json(out / "leakage.json", {"violations": violations, "count": len(violations)})
    if violations:
        raise LeakageError(f"{len(violations)} leakage violations; see {out / 'leakage.json'}")
    write_manifest(
        manifest,
        out,
        {
            "dataset": ctx.cfg.name,
            "config_fingerprint": ctx.cfg.fingerprint(),
            "seed": split_cfg.seed,
            "ratios": dict(split_cfg.ratios),
            "sequence_block_size": split_cfg.sequence_block_size,
            "sequence_embargo": split_cfg.sequence_embargo,
            "phash_hamming_threshold": split_cfg.phash_hamming_threshold,
            "phash_subset_thresholds": dict(split_cfg.phash_subset_thresholds),
            "near_duplicate_verification": dict(
                split_cfg.near_duplicate_verification.model_dump(mode="json")
            ),
            "embedding_candidates": _embedding_settings(ctx),
            "embedding_pairs_sha256": load_embedding_pairs(ctx)[1],
            "near_duplicate_pairs_used": len(pairs),
            "max_group_fraction": split_cfg.max_group_fraction,
            "oversize_group_policy": split_cfg.oversize_group_policy,
            "subsets": list(ctx.cfg.subsets.include),
        },
    )
    write_csv(out / "split_summary.csv", split_summary(manifest, split_cfg.ratios))
    # The grouping edges themselves, so the manifest can be rebuilt without re-matching.
    edge_columns = [
        c for c in ("image_a", "image_b", "distance", "source", "inliers") if c in pairs
    ]
    write_csv(out / "split_edges.csv", pairs[edge_columns].sort_values(["image_a", "image_b"]))
    oversize = oversize_groups(manifest, split_cfg.max_group_fraction)
    oversize["split"] = oversize["group_id"].map(manifest.groupby("group_id")["split"].first())
    write_csv(out / "oversize_groups.csv", oversize)
    if split_cfg.near_duplicate_verification.method != "none":
        candidates = pd.read_csv(ctx.out_dir / "hashes" / "verification" / "verified_pairs.csv")
        write_csv(out / "cross_split_candidates.csv", cross_split_report(manifest, candidates))
    return manifest


# --------------------------------------------------------------------------- convert
def run_convert(ctx: Context, manifest_dir: Path | None = None) -> dict[str, Any]:
    """Write YOLO labels for every manifest image, image lists and ``data.yaml``."""
    manifest = load_manifest(manifest_dir or ctx.out_dir / "splits")
    records = {r.image_id: r for r in ctx.records()}
    missing = sorted(set(manifest["image_id"]) - set(records))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} manifest images not found on disk, e.g. {missing[:5]}"
        )

    from roadguard.data.audit import read_image_size

    mapper = ClassMapper.from_config(ctx.cfg.classes)
    totals = ConversionStats()
    per_split: dict[str, ConversionStats] = {s: ConversionStats() for s in SPLIT_NAMES}
    background_ids: set[str] = set()
    for row in manifest.itertuples(index=False):
        image_id, split = str(row.image_id), str(row.split)
        rec = records[image_id]
        size = read_image_size(rec.image_path, decode=False)
        if size is None:
            raise ValueError(f"Unreadable image in manifest: {rec.image_path}")
        ann = parse_voc(rec.xml_path) if rec.xml_path is not None else None
        boxes, stats = convert_annotation(ann, size[0], size[1], mapper)
        write_yolo_labels(label_path_for(rec.image_path), boxes)
        totals.merge(stats)
        if split in per_split:
            per_split[split].merge(stats)
        if not boxes:
            background_ids.add(image_id)

    yolo_dir = ctx.out_dir / "yolo"
    list_paths = _write_image_lists(ctx, manifest, records, background_ids, yolo_dir)
    data_yaml = {
        "path": str(yolo_dir.resolve().as_posix()),
        **{split: str(p.resolve().as_posix()) for split, p in list_paths.items()},
        "names": {int(k): v for k, v in ctx.cfg.classes.names.items()},
    }
    (yolo_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )
    report = {
        "total": totals.as_dict(),
        "per_split": {s: st.as_dict() for s, st in per_split.items()},
        "class_names": {str(k): v for k, v in ctx.cfg.classes.names.items()},
    }
    write_json(yolo_dir / "conversion_stats.json", report)
    return report


def _write_image_lists(
    ctx: Context,
    manifest: pd.DataFrame,
    records: dict[str, ImageRecord],
    background_ids: set[str],
    yolo_dir: Path,
) -> dict[str, Path]:
    yolo_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    bg_cfg = ctx.cfg.background
    for split in SPLIT_NAMES:
        ids = sorted(manifest.loc[manifest["split"] == split, "image_id"])
        if split == "train":
            if not bg_cfg.keep:
                ids = [i for i in ids if i not in background_ids]
            elif bg_cfg.max_fraction is not None:
                ids = _cap_background(ids, background_ids, bg_cfg.max_fraction, ctx.cfg.split.seed)
        path = yolo_dir / f"{split}.txt"
        path.write_text(
            "".join(f"{records[i].image_path.resolve().as_posix()}\n" for i in ids),
            encoding="utf-8",
            newline="\n",
        )
        paths[split] = path
    return paths


def _cap_background(
    ids: list[str], background: set[str], max_fraction: float, seed: int
) -> list[str]:
    fg = [i for i in ids if i not in background]
    bg = [i for i in ids if i in background]
    if max_fraction >= 1.0:
        return ids
    allowed = int(max_fraction * len(fg) / (1.0 - max_fraction))
    if len(bg) > allowed:
        rng = np.random.default_rng(seed)
        bg = sorted(bg[i] for i in rng.choice(len(bg), size=allowed, replace=False))
    return sorted(fg + bg)


# --------------------------------------------------------------------------- validate
def run_validate(ctx: Context) -> dict[str, Any]:
    yolo_dir = ctx.out_dir / "yolo"
    image_paths: list[Path] = []
    for split in SPLIT_NAMES:
        list_file = yolo_dir / f"{split}.txt"
        image_paths += [
            Path(line) for line in list_file.read_text(encoding="utf-8").splitlines() if line
        ]
    checked, issues = validate_labels(image_paths, ctx.cfg.classes.num_classes, label_path_for)
    report = {
        "checked_label_files": checked,
        "issues": len(issues),
        "examples": [vars(i) for i in issues[:50]],
    }
    write_json(yolo_dir / "validation.json", report)
    if issues:
        raise LabelValidationError(
            f"{len(issues)} label issues; see {yolo_dir / 'validation.json'}"
        )
    return report

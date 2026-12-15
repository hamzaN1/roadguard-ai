"""Reproducible, checksummed split manifests.

A manifest is a CSV of image ids (no paths, no pixels) plus a JSON sidecar recording the
configuration fingerprint, seed and SHA-256 of the CSV. Manifests are small and committed to
Git; machine-specific image-path lists are generated from them at training time.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from roadguard.common.hashing import sha256_file

MANIFEST_CSV = "manifest.csv"
MANIFEST_META = "manifest_meta.json"


class ManifestIntegrityError(RuntimeError):
    pass


def write_manifest(manifest: pd.DataFrame, out_dir: Path, meta: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / MANIFEST_CSV
    ordered = manifest.sort_values("image_id").reset_index(drop=True)
    # Byte-stable output: fixed column order, LF line endings, no index.
    ordered.to_csv(csv_path, index=False, lineterminator="\n")
    counts = ordered.groupby("split").size().to_dict()
    sidecar = {
        **meta,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rows": len(ordered),
        "split_counts": {str(k): int(v) for k, v in sorted(counts.items())},
        "csv_sha256": sha256_file(csv_path),
    }
    (out_dir / MANIFEST_META).write_text(
        json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8"
    )
    return csv_path


def load_manifest(out_dir: Path, verify: bool = True) -> pd.DataFrame:
    csv_path = out_dir / MANIFEST_CSV
    if verify:
        meta = json.loads((out_dir / MANIFEST_META).read_text(encoding="utf-8"))
        actual = sha256_file(csv_path)
        if actual != meta["csv_sha256"]:
            raise ManifestIntegrityError(
                f"{csv_path} sha256 {actual} != recorded {meta['csv_sha256']}; "
                "the manifest was modified after creation."
            )
    df = pd.read_csv(csv_path, dtype={"sequence_index": "Int64"})
    if "exclusion_reason" in df:
        df["exclusion_reason"] = df["exclusion_reason"].fillna("").astype(str)
    return df

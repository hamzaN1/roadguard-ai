"""Small helpers for writing Markdown/JSON reports without extra dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4g}") -> str:
    if df.empty:
        return "_(no rows)_\n"

    def _fmt(value: Any) -> str:
        if isinstance(value, float):
            return "" if pd.isna(value) else float_fmt.format(value)
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")

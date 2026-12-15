"""Explicit mapping from raw RDD2022 label names to YOLO class ids."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from roadguard.common.config import ClassConfig


class UnknownLabelError(ValueError):
    """Raised for a label that is neither kept nor explicitly dropped."""


@dataclass(frozen=True)
class ClassMapper:
    name_to_id: Mapping[str, int]
    drop: frozenset[str]
    unknown_policy: Literal["error", "drop"] = "error"

    @classmethod
    def from_config(cls, cfg: ClassConfig) -> ClassMapper:
        return cls(
            name_to_id=dict(cfg.name_to_id),
            drop=frozenset(cfg.drop_labels),
            unknown_policy=cfg.unknown_label_policy,
        )

    def map(self, label: str) -> int | None:
        """Return the class id for ``label``, or ``None`` if it is explicitly dropped.

        Matching is exact (after stripping whitespace): label variants must be listed
        explicitly in the configuration rather than guessed.
        """
        name = label.strip()
        if name in self.name_to_id:
            return self.name_to_id[name]
        if name in self.drop or self.unknown_policy == "drop":
            return None
        raise UnknownLabelError(
            f"Label {name!r} is neither mapped nor listed in classes.drop_labels. "
            "Audit the label set and update configs/dataset.yaml explicitly."
        )

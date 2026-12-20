"""Typed, validated tuning knobs for the hybrid privacy detector.

Every default equals the value that used to be hard-coded in ``object_detector.py``,
so loading an empty ``model.tuning`` section reproduces the historical behaviour
exactly (guarded by ``tests/test_golden_detections.py``).

Change these numbers only together with an evaluation report: they trade recall
(exposure risk) against over-masking.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class SceneChangeTuning:
    """Mean/max absolute delta on a 16x9 green-channel thumbnail."""

    qr_mean_delta: float = 2.5
    qr_max_delta: float = 10.0
    document_mean_delta: float = 5.5
    document_max_delta: float = 16.0


@dataclass(frozen=True, slots=True)
class SemanticFilterTuning:
    """Text-evidence verification of learned card/document proposals."""

    # Reject frame-filling proposals unless confident.
    large_box_area: float = 0.65
    large_box_min_confidence: float = 0.55
    huge_box_area: float = 0.92
    huge_box_min_confidence: float = 0.70
    # Dynamic confidence floor = min(cap, base + offset).
    big_box_area: float = 0.12
    big_box_floor_cap: float = 0.45
    big_box_floor_offset: float = 0.20
    normal_floor_cap: float = 0.34
    normal_floor_offset: float = 0.09
    # Confident, not-too-large proposals may rely on blurred text (motion).
    motion_relaxed_confidence: float = 0.74
    motion_relaxed_max_area: float = 0.35
    # Invariant A: ID-1 cards are not dark, square, multi-row wall menus.
    menu_board_min_area: float = 0.05
    menu_board_min_aspect: float = 0.78
    menu_board_max_aspect: float = 1.25
    menu_board_min_rows: int = 5
    menu_board_max_median: float = 80.0
    # Invariant B: tall slabs must carry text across the whole card body.
    slab_min_area: float = 0.10
    slab_min_height_ratio: float = 1.05
    # Documents/receipts are paper: reject saturated surfaces.
    document_max_saturation: float = 75.0
    # Unselected proposals above this score still suppress heuristic duplicates.
    unselected_suppression_confidence: float = 0.72


@dataclass(frozen=True, slots=True)
class QRTuning:
    refresh_interval: int = 45
    confidence: float = 0.96
    opencv_max_side: int = 320
    opencv_min_side: int = 16
    opencv_min_aspect: float = 0.55
    opencv_max_aspect: float = 1.80
    opencv_max_area: float = 0.30
    opencv_min_contrast: float = 28.0


@dataclass(frozen=True, slots=True)
class DocumentRecoveryTuning:
    """DBNet text clusters and rotated re-detection of canonical documents."""

    refresh_interval: int = 45
    cluster_confidence: float = 0.82
    known_cover_ratio: float = 0.45
    known_iou: float = 0.30
    max_side: int = 640
    min_side: int = 64
    upright_angle: float = 14.0
    upright_min_confidence: float = 0.58
    angle_separation: float = 18.0
    dark_surface_max_area: float = 0.16
    excluded_zone_min_value: float = 160.0
    excluded_zone_max_saturation: float = 50.0


@dataclass(frozen=True, slots=True)
class DetectorTuning:
    scene: SceneChangeTuning = field(default_factory=SceneChangeTuning)
    semantic: SemanticFilterTuning = field(default_factory=SemanticFilterTuning)
    qr: QRTuning = field(default_factory=QRTuning)
    documents: DocumentRecoveryTuning = field(default_factory=DocumentRecoveryTuning)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> DetectorTuning:
        """Build from ``model.tuning``; unknown keys or wrong types raise ``ValueError``."""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("model.tuning phải là mapping")
        tuning = cls()
        sections = {f.name for f in fields(cls)}
        unknown = set(raw) - sections
        if unknown:
            raise ValueError(f"model.tuning có mục không hỗ trợ: {sorted(unknown)}")
        updates = {name: _section(getattr(tuning, name), raw[name], name) for name in raw}
        return replace(tuning, **updates)


def _section(default: Any, raw: Any, name: str) -> Any:
    if not isinstance(raw, Mapping):
        raise ValueError(f"model.tuning.{name} phải là mapping")
    known = {f.name: f for f in fields(default)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"model.tuning.{name} có khóa không hỗ trợ: {sorted(unknown)}")
    values: dict[str, Any] = {}
    for key, value in raw.items():
        expected = type(getattr(default, key))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"model.tuning.{name}.{key} phải là số")
        if expected is int and not isinstance(value, int):
            raise ValueError(f"model.tuning.{name}.{key} phải là số nguyên")
        if value < 0:
            raise ValueError(f"model.tuning.{name}.{key} phải >= 0")
        values[key] = expected(value)
    return replace(default, **values)

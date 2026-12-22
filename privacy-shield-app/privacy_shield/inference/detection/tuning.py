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

# Field-name conventions drive validation so new knobs are checked automatically:
#   *_area, *_confidence, *_ratio, *_iou  -> fraction in [0, 1]
#   *_interval, *_side, *_rows            -> integer >= 1
#   everything else                       -> finite number >= 0
_FRACTION_SUFFIXES = ("_area", "_confidence", "_ratio", "_iou")
_POSITIVE_INT_SUFFIXES = ("_interval", "_side", "_rows")


@dataclass(frozen=True, slots=True)
class SceneChangeTuning:
    """Mean/max absolute delta on a 16x9 green-channel thumbnail."""

    qr_mean_delta: float = 2.5
    qr_max_delta: float = 10.0
    document_mean_delta: float = 5.5
    document_max_delta: float = 16.0
    active_recovery_max_delta: float = 6.0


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
    # Invariant A: ID-1 cards are not dark portrait/square/widescreen multi-row boards, monitors, or square calendars.
    menu_board_min_area: float = 0.05
    menu_board_min_aspect: float = 0.40
    menu_board_max_aspect: float = 2.40
    menu_board_min_rows: int = 5
    menu_board_max_median: float = 80.0
    square_grid_min_area: float = 0.08
    square_grid_min_aspect: float = 0.85
    square_grid_max_aspect: float = 1.18
    square_grid_min_rows: int = 3
    square_grid_min_span_ratio: float = 0.55
    # Invariant B: tall slabs must carry text across the whole card body.
    slab_min_area: float = 0.10
    slab_min_height_factor: float = 1.05
    # Documents/receipts are paper (including bright uniform pastel sticky notes); reject OLED/saturated graphics.
    document_max_saturation: float = 75.0
    document_min_value: float = 45.0
    sticky_note_min_value: float = 195.0
    sticky_note_max_saturation: float = 165.0
    sticky_note_max_std_saturation: float = 42.0
    # Unselected proposals above this score suppress heuristic duplicates and runner-up ghosts.
    unselected_suppression_confidence: float = 0.72
    unselected_dominance_margin: float = 0.15
    cross_class_iou: float = 0.55
    # Unselected 'cell phone' boxes suppress overlapping card/document hallucinations without dropping smaller cards on a phone.
    unselected_phone_confidence: float = 0.25
    unselected_phone_iou: float = 0.44
    unselected_phone_cover_ratio: float = 0.75
    unselected_phone_min_area_ratio: float = 0.52
    # Electronic monitor/laptop screens ('tv', 'laptop') are never paper cards/documents.
    unselected_screen_confidence: float = 0.45
    unselected_screen_iou: float = 0.50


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
        """Build from ``model.tuning``; unknown keys, wrong types or out-of-range values raise ``ValueError``."""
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
    known = {f.name for f in fields(default)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"model.tuning.{name} có khóa không hỗ trợ: {sorted(unknown)}")
    values = {key: _validated(f"model.tuning.{name}.{key}", key, getattr(default, key), value)
              for key, value in raw.items()}
    return replace(default, **values)


def _validated(path: str, key: str, default: Any, value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value or value in (
        float("inf"), float("-inf"),
    ):
        raise ValueError(f"{path} phải là số hữu hạn")
    if isinstance(default, int):
        if not isinstance(value, int):
            raise ValueError(f"{path} phải là số nguyên")
        if key.endswith(_POSITIVE_INT_SUFFIXES) and value < 1:
            raise ValueError(f"{path} phải >= 1")
    if value < 0:
        raise ValueError(f"{path} phải >= 0")
    if (key.endswith(_FRACTION_SUFFIXES) or key == "confidence") and value > 1:
        raise ValueError(f"{path} phải nằm trong [0, 1]")
    return type(default)(value)

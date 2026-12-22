"""Verify learned card/document proposals with printed-text evidence."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

import cv2
import numpy as np

from privacy_shield.contracts import BBox
from privacy_shield.inference.detection.tuning import SemanticFilterTuning
from privacy_shield.inference.onnx_text_detector import RoiTextLayout
from privacy_shield.privacy.temporal_smoothing import calculate_iou

TEXT_VERIFIED_CLASSES: frozenset[str] = frozenset({"id_card", "credit_card", "receipt", "document"})
_ROI_CACHE_LIMIT = 32


def suppress_dominated_by_unselected(
    verified: Sequence[dict[str, Any]],
    selected_classes: Collection[str] | None,
    *,
    min_winner_confidence: float,
    min_margin: float,
    min_iou: float,
) -> list[dict[str, Any]]:
    """Drop selected runner-up ghosts when a confident unselected class clearly owns the box."""
    if selected_classes is None:
        return list(verified)
    unselected_winners = [
        d for d in verified
        if d["class_name"] not in selected_classes and float(d["confidence"]) >= min_winner_confidence
    ]
    if not unselected_winners:
        return [d for d in verified if d["class_name"] in selected_classes]
    kept: list[dict[str, Any]] = []
    for det in verified:
        if det["class_name"] not in selected_classes:
            continue
        conf = float(det["confidence"])
        if any(
            float(w["confidence"]) - conf >= min_margin
            and calculate_iou(det["bbox"], w["bbox"]) >= min_iou
            for w in unselected_winners
        ):
            continue
        kept.append(det)
    return kept


def roi_layout(text_detector: Any, frame: np.ndarray, bbox: BBox) -> RoiTextLayout:
    """Analyse one ROI, supporting legacy detectors that only expose ``has_printed_text``."""
    if hasattr(text_detector, "analyze_roi"):
        layout: RoiTextLayout = text_detector.analyze_roi(frame, bbox)
        return layout
    has_text = bool(text_detector.has_printed_text(frame, bbox))
    return RoiTextLayout(
        has_text, has_text, 1 if has_text else 0, 0.1 if has_text else 1.0, 0.9 if has_text else 0.0,
    )


class SemanticVerifier:
    def __init__(self, tuning: SemanticFilterTuning) -> None:
        self.tuning = tuning
        self._roi_cache: dict[tuple[int, int, int, int, int], RoiTextLayout] = {}

    def reset(self) -> None:
        self._roi_cache = {}

    def cached_layout(self, text_detector: Any, frame: np.ndarray, bbox: BBox) -> RoiTextLayout | None:
        """ROI analysis memoised on box geometry plus a cheap pixel digest."""
        if text_detector is None:
            return None
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, bbox[0]), max(0, bbox[1])
        x2, y2 = min(fw, bbox[2]), min(fh, bbox[3])
        if x2 <= x1 or y2 <= y1:
            return RoiTextLayout(False, False, 0, 1.0, 0.0)
        sub = frame[y1:y2:2, x1:x2:2]
        digest = int(sub.sum()) ^ (int(sub.std() * 100) << 16)
        key = (x1, y1, x2, y2, digest)
        if key in self._roi_cache:
            return self._roi_cache[key]
        layout = roi_layout(text_detector, frame, (x1, y1, x2, y2))
        if len(self._roi_cache) >= _ROI_CACHE_LIMIT:
            self._roi_cache.clear()
        self._roi_cache[key] = layout
        return layout

    def filter(
        self,
        source_frame: np.ndarray,
        raw_detections: Sequence[dict[str, Any]],
        *,
        text_detector: Any,
        base_confidence: float,
        use_cache: bool,
        raw_dark_frame: np.ndarray | None = None,
        vetoed_boxes: list[BBox] | None = None,
    ) -> list[dict[str, Any]]:
        t = self.tuning
        height, width = source_frame.shape[:2]
        frame_area = float(max(1, height * width))
        dark_ref = raw_dark_frame if raw_dark_frame is not None else source_frame
        accepted: list[dict[str, Any]] = []

        for det in raw_detections:
            cls_name = det["class_name"]
            conf = float(det["confidence"])
            x1, y1, x2, y2 = det["bbox"]
            box_area = float(max(0, x2 - x1) * max(0, y2 - y1))

            if cls_name in TEXT_VERIFIED_CLASSES and text_detector is not None:
                if (box_area > frame_area * t.large_box_area and conf < t.large_box_min_confidence) or (
                    box_area > frame_area * t.huge_box_area and conf < t.huge_box_min_confidence
                ):
                    continue
                floor_large = min(t.big_box_floor_cap, base_confidence + t.big_box_floor_offset)
                floor_norm = min(t.normal_floor_cap, base_confidence + t.normal_floor_offset)
                floor = floor_large if box_area > frame_area * t.big_box_area else floor_norm
                if conf < max(base_confidence, floor):
                    continue

                layout = (
                    self.cached_layout(text_detector, source_frame, (x1, y1, x2, y2))
                    if use_cache
                    else roi_layout(text_detector, source_frame, (x1, y1, x2, y2))
                )
                if layout is None:
                    continue
                motion_relaxed = (
                    conf >= max(t.motion_relaxed_confidence, base_confidence)
                    and box_area <= frame_area * t.motion_relaxed_max_area
                )
                if not (layout.has_blurred_text if motion_relaxed else layout.has_clear_text):
                    continue

                if cls_name in {"id_card", "credit_card"}:
                    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                    aspect = bw / bh
                    if (
                        box_area > frame_area * t.square_grid_min_area
                        and t.square_grid_min_aspect <= aspect <= t.square_grid_max_aspect
                        and layout.horizontal_rows >= t.square_grid_min_rows
                        and (layout.max_y_frac - layout.min_y_frac) >= t.square_grid_min_span_ratio
                    ):
                        if vetoed_boxes is not None:
                            vetoed_boxes.append((x1, y1, x2, y2))
                        continue
                    if (
                        box_area > frame_area * t.menu_board_min_area
                        and t.menu_board_min_aspect <= aspect <= t.menu_board_max_aspect
                        and layout.horizontal_rows >= t.menu_board_min_rows
                    ):
                        patch = dark_ref[max(0, y1): min(height, y2), max(0, x1): min(width, x2)]
                        if patch.size > 0 and float(np.median(patch)) < t.menu_board_max_median:
                            if vetoed_boxes is not None:
                                vetoed_boxes.append((x1, y1, x2, y2))
                            continue
                    has_badge_text_block = (
                        layout.horizontal_rows >= 2 and (layout.max_y_frac - layout.min_y_frac) >= 0.18
                    )
                    if (
                        not motion_relaxed
                        and box_area > frame_area * t.slab_min_area
                        and bh > bw * t.slab_min_height_factor
                        and not (layout.spans_card_body or has_badge_text_block)
                    ):
                        continue
                elif cls_name in {"document", "receipt"}:
                    patch = dark_ref[max(0, y1): min(height, y2), max(0, x1): min(width, x2)]
                    if patch.size > 0:
                        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                        med_s = float(np.median(hsv[:, :, 1]))
                        med_v = float(np.median(hsv[:, :, 2]))
                        is_pastel_note = (
                            med_v >= t.sticky_note_min_value
                            and med_s <= t.sticky_note_max_saturation
                            and float(np.std(hsv[:, :, 1])) <= t.sticky_note_max_std_saturation
                        )
                        if med_v < t.document_min_value or (
                            med_s > t.document_max_saturation and not is_pastel_note
                        ):
                            continue
            elif conf < base_confidence:
                continue

            accepted.append(det)
        return accepted

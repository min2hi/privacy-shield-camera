"""Verify learned card/document proposals with printed-text evidence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from privacy_shield.contracts import BBox
from privacy_shield.inference.detection.tuning import SemanticFilterTuning
from privacy_shield.inference.onnx_text_detector import RoiTextLayout

TEXT_VERIFIED_CLASSES: frozenset[str] = frozenset({"id_card", "credit_card", "receipt", "document"})
_ROI_CACHE_LIMIT = 32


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
                    if (
                        box_area > frame_area * t.menu_board_min_area
                        and t.menu_board_min_aspect <= bw / bh <= t.menu_board_max_aspect
                        and layout.horizontal_rows >= t.menu_board_min_rows
                    ):
                        patch = dark_ref[max(0, y1): min(height, y2), max(0, x1): min(width, x2)]
                        if patch.size > 0 and float(np.median(patch)) < t.menu_board_max_median:
                            continue
                    if (
                        box_area > frame_area * t.slab_min_area
                        and bh > bw * t.slab_min_height_factor
                        and not layout.spans_card_body
                    ):
                        continue
                elif cls_name in {"document", "receipt"}:
                    patch = dark_ref[max(0, y1): min(height, y2), max(0, x1): min(width, x2)]
                    if patch.size > 0:
                        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                        if (
                            float(np.median(hsv[:, :, 1])) > t.document_max_saturation
                            or float(np.median(hsv[:, :, 2])) < t.document_min_value
                        ):
                            continue
            elif conf < base_confidence:
                continue

            accepted.append(det)
        return accepted

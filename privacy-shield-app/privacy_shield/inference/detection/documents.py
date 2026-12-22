"""Recover close-up or rotated documents that the upright detector misses.

Two complementary signals, both throttled to scene changes:

* DBNet text clusters that no known box explains become generic document masks.
* Dominant text orientation drives a rotated re-run of the primary model, so a
  tilted card is re-detected upright and mapped back to frame coordinates.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from privacy_shield.contracts import BBox
from privacy_shield.inference.detection.semantic import (
    SemanticVerifier,
    suppress_dominated_by_unselected,
)
from privacy_shield.inference.detection.tuning import DocumentRecoveryTuning
from privacy_shield.inference.onnx_text_detector import TextOrientationCandidate
from privacy_shield.privacy.temporal_smoothing import calculate_iou

CLOSEUP_PRIORITY: tuple[str, ...] = ("document", "receipt", "id_card", "credit_card")
_DARK_CARD_LUT: np.ndarray = np.array(
    [min(255, round(((idx / 255.0) ** 0.48) * 255.0)) for idx in range(256)],
    dtype=np.uint8,
)


@dataclass(frozen=True, slots=True)
class PrimaryModel:
    """What rotated re-detection needs from the primary learned model."""

    model: Any
    name_to_id: Mapping[str, int]
    learned_confidence: Mapping[str, float]
    confidence: float
    iou: float


class DocumentRecoveryStage:
    def __init__(self, tuning: DocumentRecoveryTuning, verifier: SemanticVerifier) -> None:
        self.tuning = tuning
        self.verifier = verifier
        self.reset()

    def reset(self) -> None:
        self._tick = 0
        self._clusters: list[BBox] = []
        self._canonical: list[dict[str, Any]] = []
        self._previous_known = 0
        self._previous_zones: tuple[BBox, ...] = ()
        self._previous_rules: tuple[object, ...] = ()

    def detect(
        self,
        frame: np.ndarray,
        wanted: Collection[str] | None,
        *,
        text_detector: Any,
        primary: PrimaryModel | None,
        excluded_zones: Sequence[BBox],
        known: Sequence[dict[str, Any]],
        semantic_boxes: Sequence[BBox],
        scene_changed: bool,
        active_changed: bool = False,
    ) -> list[dict[str, Any]]:
        """Return new document detections not already explained by ``known``."""
        active = [c for c in CLOSEUP_PRIORITY if wanted is None or c in wanted]
        if text_detector is None or not active:
            return []
        t = self.tuning
        all_known = list(known)
        non_qr_known_boxes = [d["bbox"] for d in all_known if d.get("class_name") != "qr_code"]
        known_boxes = list({*semantic_boxes, *non_qr_known_boxes})
        raw_zones = tuple((int(z[0]), int(z[1]), int(z[2]), int(z[3])) for z in excluded_zones)
        zones_changed = len(raw_zones) != len(self._previous_zones) or any(
            max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]), abs(a[3] - b[3])) > 16
            for a, b in zip(raw_zones, self._previous_zones, strict=True)
        )
        conf_key = (round(primary.confidence, 4), round(primary.iou, 4)) if primary is not None else None
        rules_key: tuple[object, ...] = (*active, conf_key)
        has_active_recovery = bool(self._clusters or self._canonical)
        if (
            scene_changed
            or (has_active_recovery and active_changed)
            or self._tick % t.refresh_interval == 0
            or len(known_boxes) < self._previous_known
            or zones_changed
            or rules_key != self._previous_rules
        ):
            self._clusters, self._canonical = self._analyse(
                frame, text_detector, primary, active, excluded_zones, known_boxes,
            )
            self._previous_zones = raw_zones
        self._tick += 1
        self._previous_known = len(known_boxes)
        self._previous_rules = rules_key

        min_conf = primary.confidence if primary is not None else 0.0
        found: list[dict[str, Any]] = []
        for candidate in self._canonical:
            if float(candidate["confidence"]) < min_conf:
                continue
            if not self._canonical_explained(candidate["bbox"], all_known):
                found.append(dict(candidate))
                all_known.append(candidate)

        for box in self._clusters:
            if not self._explained(box, all_known):
                found.append({
                    "class_name": active[0], "confidence": t.cluster_confidence,
                    "bbox": box, "source": "text_cluster",
                })
        return found

    def _canonical_explained(self, box: BBox, known: Sequence[dict[str, Any]]) -> bool:
        cx1, cy1, cx2, cy2 = box
        area = max(1, (cx2 - cx1) * (cy2 - cy1))
        for item in known:
            kx1, ky1, kx2, ky2 = item["bbox"]
            inter = max(0, min(cx2, kx2) - max(cx1, kx1)) * max(0, min(cy2, ky2) - max(cy1, ky1))
            if item.get("class_name") == "qr_code":
                if inter / area >= 0.80:
                    return True
                continue
            if calculate_iou(box, item["bbox"]) >= self.tuning.known_iou:
                return True
        return False

    def _explained(self, box: BBox, known: Sequence[dict[str, Any]]) -> bool:
        cx1, cy1, cx2, cy2 = box
        area = max(1, (cx2 - cx1) * (cy2 - cy1))
        for item in known:
            kx1, ky1, kx2, ky2 = item["bbox"]
            inter = max(0, min(cx2, kx2) - max(cx1, kx1)) * max(0, min(cy2, ky2) - max(cy1, ky1))
            if item.get("class_name") == "qr_code":
                if inter / area >= 0.80:
                    return True
                continue
            if inter / area >= self.tuning.known_cover_ratio or calculate_iou(box, item["bbox"]) >= self.tuning.known_iou:
                return True
        return False

    def _analyse(self, frame, text_detector, primary, active, excluded_zones, known_boxes):
        orients: list[TextOrientationCandidate] = []
        if hasattr(text_detector, "analyze_scene_text"):
            clusters, orients = text_detector.analyze_scene_text(
                frame, excluded_zones=excluded_zones, known_boxes=known_boxes,
            )
        else:
            clusters = text_detector.detect_closeup_text_documents(
                frame, excluded_zones=excluded_zones, known_boxes=known_boxes,
            )
        canonical: list[dict[str, Any]] = []
        if orients and primary is not None:
            running = list(known_boxes)
            for orient in orients:
                for doc in self._recover(frame, orient, primary, active, excluded_zones, running, text_detector):
                    canonical.append(doc)
                    running.append(doc["bbox"])
        return clusters, canonical

    def _recover(
        self,
        frame: np.ndarray,
        orient: TextOrientationCandidate,
        primary: PrimaryModel,
        active: Sequence[str],
        excluded_zones: Sequence[BBox],
        known_boxes: Sequence[BBox],
        text_detector: Any,
    ) -> list[dict[str, Any]]:
        t = self.tuning
        active_set = {c for c in active if c in primary.name_to_id}
        if not active_set:
            return []
        yolo_ids = sorted(
            idx for name, idx in primary.name_to_id.items() if primary.learned_confidence.get(name, 0.0) < 1.0
        )
        fh, fw = frame.shape[:2]
        frame_area = float(max(1, fh * fw))
        scale = min(1.0, t.max_side / max(fw, fh))
        sw, sh = max(t.min_side, round(fw * scale)), max(t.min_side, round(fh * scale))
        small_raw = (
            cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else (frame.copy() if known_boxes else frame)
        )
        if known_boxes:
            if small_raw is frame:
                small_raw = small_raw.copy()
            fill = int(np.median(small_raw))
            for kx1, ky1, kx2, ky2 in known_boxes:
                sx1, sy1 = max(0, int(kx1 * scale)), max(0, int(ky1 * scale))
                sx2, sy2 = min(sw, int(np.ceil(kx2 * scale))), min(sh, int(np.ceil(ky2 * scale)))
                small_raw[sy1:sy2, sx1:sx2] = fill

        small_src = cv2.LUT(small_raw, _DARK_CARD_LUT) if orient.is_dark_surface else small_raw
        inv_sx, inv_sy = fw / sw, fh / sh
        tcx, tcy = orient.cx * scale, orient.cy * scale
        phi = orient.angle_deg
        angles: list[float] = [0.0] if orient.is_dark_surface else []
        for raw_angle in (phi, phi + 180.0):
            angle = raw_angle % 360.0
            if not orient.is_dark_surface and min(angle, 360.0 - angle) <= t.upright_angle:
                continue
            if all(min(abs(angle - p), 360.0 - abs(angle - p)) > t.angle_separation for p in angles):
                angles.append(angle)

        for angle in angles:
            if angle == 0.0:
                rot_src, rot_dark, inv_mat = small_src, small_raw, None
            else:
                mat = cv2.getRotationMatrix2D((tcx, tcy), angle, 1.0)
                mat[0, 2] += sw / 2.0 - tcx
                mat[1, 2] += sh / 2.0 - tcy
                rot_src = cv2.warpAffine(small_src, mat, (sw, sh), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
                rot_dark = (
                    cv2.warpAffine(small_raw, mat, (sw, sh), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                    if orient.is_dark_surface else rot_src
                )
                inv_mat = cv2.invertAffineTransform(mat)

            hits = primary.model.detect(rot_src, yolo_ids, primary.confidence, primary.iou)
            sem_t = self.verifier.tuning
            verified = suppress_dominated_by_unselected(
                self.verifier.filter(
                    rot_src, hits, text_detector=text_detector, base_confidence=primary.confidence,
                    use_cache=False, raw_dark_frame=rot_dark,
                ),
                active_set,
                min_winner_confidence=sem_t.unselected_suppression_confidence,
                min_margin=sem_t.unselected_dominance_margin,
                min_iou=sem_t.cross_class_iou,
            )
            recovered: list[dict[str, Any]] = []
            for hit in verified:
                if hit["class_name"] not in active_set:
                    continue
                if float(hit["confidence"]) < primary.learned_confidence.get(hit["class_name"], 0.0):
                    continue
                if (
                    not orient.is_dark_surface and abs(phi) <= t.upright_angle
                    and float(hit["confidence"]) < max(t.upright_min_confidence, primary.confidence)
                ):
                    continue
                x1, y1, x2, y2 = hit["bbox"]
                if inv_mat is not None:
                    corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
                    mapped = cv2.transform(corners, inv_mat)[0]
                    fx1 = max(0, int(np.floor(mapped[:, 0].min() * inv_sx)))
                    fy1 = max(0, int(np.floor(mapped[:, 1].min() * inv_sy)))
                    fx2 = min(fw, int(np.ceil(mapped[:, 0].max() * inv_sx)))
                    fy2 = min(fh, int(np.ceil(mapped[:, 1].max() * inv_sy)))
                else:
                    fx1 = max(0, int(np.floor(x1 * inv_sx)))
                    fy1 = max(0, int(np.floor(y1 * inv_sy)))
                    fx2 = min(fw, int(np.ceil(x2 * inv_sx)))
                    fy2 = min(fh, int(np.ceil(y2 * inv_sy)))
                if fx2 <= fx1 or fy2 <= fy1:
                    continue
                fbw, fbh = fx2 - fx1, fy2 - fy1
                if (
                    inv_mat is not None
                    and hit["class_name"] in {"id_card", "credit_card"}
                    and fbw * fbh > frame_area * sem_t.square_grid_min_area
                    and sem_t.square_grid_min_aspect <= (fbw / fbh) <= sem_t.square_grid_max_aspect
                ):
                    orig_layout = self.verifier.cached_layout(text_detector, frame, (fx1, fy1, fx2, fy2))
                    if (
                        orig_layout is not None
                        and orig_layout.horizontal_rows >= sem_t.square_grid_min_rows
                        and (orig_layout.max_y_frac - orig_layout.min_y_frac) >= sem_t.square_grid_min_span_ratio
                    ):
                        continue
                if orient.is_dark_surface and fbw * fbh > frame_area * t.dark_surface_max_area:
                    continue
                ccx, ccy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
                verified_card = (
                    hit["class_name"] in {"id_card", "credit_card"}
                    and float(hit["confidence"]) >= max(0.55, primary.confidence)
                )
                if not verified_card and any(ex1 <= ccx <= ex2 and ey1 <= ccy <= ey2 for ex1, ey1, ex2, ey2 in excluded_zones):
                    hsv = cv2.cvtColor(frame[fy1:fy2, fx1:fx2], cv2.COLOR_BGR2HSV)
                    bright_paper = (
                        float(np.median(hsv[:, :, 2])) >= t.excluded_zone_min_value
                        and float(np.median(hsv[:, :, 1])) <= t.excluded_zone_max_saturation
                    )
                    if not bright_paper:
                        continue
                recovered.append({
                    "class_name": hit["class_name"], "confidence": float(hit["confidence"]),
                    "bbox": (fx1, fy1, fx2, fy2), "source": "heuristic",
                })
            if recovered:
                return recovered
        return []

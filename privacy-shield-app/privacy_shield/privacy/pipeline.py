"""Apply privacy rules to a single current frame."""

from __future__ import annotations

import time
from collections.abc import Sequence
from itertools import chain
from typing import Any, cast

import cv2
import numpy as np

from privacy_shield.contracts import BBox, Detection, FaceDetector, FrameMetrics, ObjectDetector
from privacy_shield.logging_config import get_logger
from privacy_shield.privacy.face_policy import face_masks_with_owners
from privacy_shield.privacy.masking import Masker
from privacy_shield.privacy.temporal_smoothing import TemporalSmoothing, calculate_iou
from privacy_shield.storage.config import ConfigLoader

logger = get_logger(__name__)
HEURISTIC_DOCUMENTS = frozenset({"id_card", "credit_card", "receipt", "document"})


def _is_heuristic_document(detection):
    return detection.get("source") in {"heuristic", "text_cluster"} and detection["class_name"] in HEURISTIC_DOCUMENTS


def _torso_zones_from_faces(faces, frame_shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    fh, fw = frame_shape[:2]
    zones: list[tuple[int, int, int, int]] = []
    for face in faces:
        landmarks = face.get("face_object")
        if landmarks is not None and len(landmarks) >= 15 and float(landmarks[-1]) < 0.65:
            continue
        x, y, w, h = face["bbox"]
        tx1 = max(0, round(x - 0.65 * w))
        ty1 = max(0, round(y + 0.95 * h))
        tx2 = min(fw, round(x + 1.65 * w))
        ty2 = min(fh, round(y + 3.60 * h))
        if tx2 > tx1 and ty2 > ty1:
            zones.append((tx1, ty1, tx2, ty2))
    return zones


def _duplicates_visible_face(detection, faces):
    if not _is_heuristic_document(detection):
        return False
    if detection.get("source") != "text_cluster" and detection["class_name"] in {"id_card", "credit_card"}:
        return False
    left, top, right, bottom = detection["bbox"]
    for face in faces:
        landmarks = face.get("face_object")
        if landmarks is None or len(landmarks) < 15 or float(landmarks[-1]) < 0.80:
            continue
        x, y, width, height = face["bbox"]
        if calculate_iou(detection["bbox"], (x, y, x + width, y + height)) < 0.40:
            continue
        # Both eyes and the nose must be inside the candidate. A card near
        # the face or covering the mouth can still be a real sensitive item.
        eyes_and_nose = zip(landmarks[4:10:2], landmarks[5:10:2], strict=True)
        if all(left < px < right and top < py < bottom for px, py in eyes_and_nose):
            return True
    return False


class PrivacyPipeline:
    def __init__(self, config: ConfigLoader, *, detector: ObjectDetector, face_recognizer: FaceDetector):
        self.config = config
        self.detector = detector
        self.face_recognizer = face_recognizer
        self.face_rec_enabled = config.get("face_recognition.enabled", True)
        self.mask_owner_face = config.get("face_recognition.mask_owner", True)
        self.mask_strangers_face = config.get("face_recognition.mask_stranger", True)
        self.smoothing = TemporalSmoothing(hold_frames=config.get("privacy.hold_frames", 5),
                                           motion_tracking=config.get("privacy.motion_tracking", False))
        self.masker = Masker(
            class_mask_presets=config.get("model.class_mask_presets", {}),
            default_mask_mode=config.get("privacy.mask_mode", "mosaic"),
            expand_ratio=config.get("privacy.expand_bbox_ratio", 0.15),
        )
        self._last_policy: tuple[object, ...] | None = None
        self._last_frame_at: float | None = None
        self._fps = 0.0

    def reset_tracking(self) -> None:
        self.smoothing.reset()
        if hasattr(self.detector, "reset_caches"):
            self.detector.reset_caches()
        self._last_policy = None
        self._last_frame_at = None
        self._fps = 0.0

    @staticmethod
    def privacy_screen(
        frame: np.ndarray | None,
        reason: str = "SAFE MODE ACTIVE",
        *,
        fallback_size: tuple[int, int] = (480, 640),
    ) -> np.ndarray:
        """Create a fail-closed frame without retaining any source pixels."""
        if (
            frame is not None
            and getattr(frame, "ndim", 0) >= 2
            and frame.shape[0] >= 2
            and frame.shape[1] >= 2
        ):
            h, w = int(frame.shape[0]), int(frame.shape[1])
        else:
            h, w = fallback_size
        screen = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(
            screen,
            "PRIVACY SHIELD",
            (max(16, w // 16), max(40, h // 2 - 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 245, 160),
            2,
        )
        cv2.putText(
            screen,
            str(reason)[:80],
            (max(16, w // 16), min(h - 20, h // 2 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        return screen

    def process_frame(
        self, frame: np.ndarray, selected_classes: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, FrameMetrics]:
        started = time.perf_counter()
        required = None if selected_classes is None else frozenset(selected_classes)
        try:
            policy = (
                required,
                self.face_rec_enabled,
                self.mask_owner_face,
                self.mask_strangers_face,
                getattr(self.detector, "confidence", None),
                getattr(self.detector, "iou", None),
            )
            if policy != self._last_policy:
                self.reset_tracking()
                self._last_policy = policy
            unsupported = sorted((required or set()) - self.detector.supported_class_names)
            if unsupported:
                return self.privacy_screen(frame, "RULE NOT AVAILABLE"), {
                    "state": "degraded", "unsupported_classes": unsupported, "detections": [],
                    "fps": 0.0, "latency_ms": 0.0, "detected_count": 0,
                }

            mask_faces = self.face_rec_enabled and (self.mask_owner_face or self.mask_strangers_face)
            need_face_context = self.face_rec_enabled and (
                mask_faces
                or required is None
                or bool(required & HEURISTIC_DOCUMENTS)
                or any(_is_heuristic_document(d) for d in self.smoothing.active_boxes)
            )
            observed_faces = self.face_recognizer.detect_faces(frame) if need_face_context else []
            torso_zones = _torso_zones_from_faces(observed_faces, frame.shape) if observed_faces else ()

            objects: list[Detection] = []
            if required is None or required:
                # Pass request-scoped context explicitly; never mutate detector state.
                objects = self.detector.detect(
                    frame, selected_classes=required, excluded_zones=tuple(torso_zones),
                )

            check_documents = self.face_rec_enabled and any(
                _is_heuristic_document(detection) for detection in chain(objects, self.smoothing.active_boxes)
            )
            faces: list[Detection] = []
            verified_owners: list[BBox] = []
            if mask_faces:
                faces, _, verified_owners = face_masks_with_owners(
                    self.face_recognizer, frame, self.mask_owner_face, self.mask_strangers_face, faces=observed_faces,
                )
            discard = None
            if (check_documents and observed_faces) or verified_owners:
                def discard(detection):
                    if (
                        verified_owners
                        and detection.get("class_name") == "face"
                        and any(calculate_iou(detection["bbox"], ob) >= 0.40 for ob in verified_owners)
                    ):
                        return True
                    return bool(check_documents and observed_faces and _duplicates_visible_face(detection, observed_faces))

            # TemporalSmoothing still stores plain dicts; the schema is enforced at this boundary.
            detections = cast(list[Detection], self.smoothing.update(
                cast(list[dict[str, Any]], objects + faces), discard=discard, frame=frame,
            ))
            processed = self.masker.apply_masks(frame, detections)
        except Exception as exc:
            logger.exception("Privacy pipeline could not process the frame")
            self.reset_tracking()
            return self.privacy_screen(frame, "PROCESSING ERROR"), {
                "state": "error", "error": str(exc), "detections": [],
                "fps": 0.0, "latency_ms": 0.0, "detected_count": 0, "unsupported_classes": [],
            }

        finished = time.perf_counter()
        if self._last_frame_at is not None and finished > self._last_frame_at:
            instant = 1 / (finished - self._last_frame_at)
            self._fps = 0.9 * self._fps + 0.1 * instant if self._fps else instant
        self._last_frame_at = finished
        return processed, {
            "state": "protected",
            "fps": round(self._fps, 1),
            "latency_ms": round((finished - started) * 1000, 1),
            "detected_count": len(detections),
            "detections": detections,
            "unsupported_classes": [],
        }

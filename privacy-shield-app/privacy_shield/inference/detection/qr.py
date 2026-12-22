"""Localise QR codes with ZXing-C++ (default) or OpenCV, throttled on static scenes."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from privacy_shield.contracts import BBox
from privacy_shield.inference import qr_regions
from privacy_shield.inference.detection.tuning import QRTuning

QRBackend = Literal["zxing", "opencv"]


class QRStage:
    def __init__(self, backend: str, tuning: QRTuning) -> None:
        if backend not in ("zxing", "opencv"):
            raise ValueError(f"Unsupported QR backend: {backend!r}")
        self.backend = backend
        self.tuning = tuning
        self.opencv_detector: Any = None
        self._cached_boxes: list[BBox] | None = None
        self._tick = 0

    def reset(self) -> None:
        self._cached_boxes = None
        self._tick = 0

    def detect(self, frame: np.ndarray, *, scene_changed: bool) -> list[dict[str, Any]]:
        boxes = self._zxing(frame, scene_changed) if self.backend == "zxing" else self._opencv(frame)
        return [
            {"class_name": "qr_code", "confidence": self.tuning.confidence, "bbox": box, "source": "heuristic"}
            for box in boxes
        ]

    def _zxing(self, frame: np.ndarray, scene_changed: bool) -> list[BBox]:
        # An empty static scene is rescanned only every ``refresh_interval`` frames.
        if self._cached_boxes == [] and not scene_changed and self._tick % self.tuning.refresh_interval != 0:
            boxes: list[BBox] = []
        else:
            boxes = qr_regions.find_qr_regions(frame)
            self._cached_boxes = boxes
        self._tick += 1
        return boxes

    def _opencv(self, frame: np.ndarray) -> list[BBox]:
        t = self.tuning
        h, w = frame.shape[:2]
        max_dim = max(w, h)
        scale = t.opencv_max_side / float(max_dim) if max_dim > t.opencv_max_side else 1.0
        sw, sh = max(40, round(w * scale)), max(40, round(h * scale))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.opencv_detector is None:
            self.opencv_detector = cv2.QRCodeDetector()
        found, symbols = self.opencv_detector.detectMulti(gray)
        if not found or symbols is None:
            found, points = self.opencv_detector.detect(gray)
            symbols = (points,) if found and points is not None else ()
        inv_x, inv_y = w / sw, h / sh
        boxes: list[BBox] = []
        for points in symbols:
            pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            if pts.size < 4 or not np.isfinite(pts).all():
                continue
            qx1, qy1 = int(np.clip(pts[:, 0].min(), 0, sw - 1)), int(np.clip(pts[:, 1].min(), 0, sh - 1))
            qx2, qy2 = int(np.clip(pts[:, 0].max(), 0, sw)), int(np.clip(pts[:, 1].max(), 0, sh))
            qw, qh = qx2 - qx1, qy2 - qy1
            if (
                qw >= t.opencv_min_side and qh >= t.opencv_min_side
                and t.opencv_min_aspect <= qw / qh <= t.opencv_max_aspect
                and qw * qh < sw * sh * t.opencv_max_area
            ):
                roi = gray[qy1:qy2, qx1:qx2]
                if roi.size > 0 and float(np.std(roi)) >= t.opencv_min_contrast:
                    boxes.append((
                        int(np.clip(qx1 * inv_x, 0, w - 1)),
                        int(np.clip(qy1 * inv_y, 0, h - 1)),
                        int(np.clip(qx2 * inv_x, 0, w)),
                        int(np.clip(qy2 * inv_y, 0, h)),
                    ))
        return boxes

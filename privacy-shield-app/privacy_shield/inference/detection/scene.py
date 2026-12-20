"""Cheap global scene-change signal used to throttle expensive heuristic stages."""

from __future__ import annotations

import cv2
import numpy as np

from privacy_shield.inference.detection.tuning import SceneChangeTuning


class SceneChangeMonitor:
    def __init__(self, tuning: SceneChangeTuning) -> None:
        self.tuning = tuning
        self._last_thumb: np.ndarray | None = None

    def reset(self) -> None:
        self._last_thumb = None

    def update(self, frame: np.ndarray) -> tuple[bool, bool]:
        """Return ``(qr_scene_changed, document_scene_changed)`` versus the previous frame."""
        thumb = cv2.resize(frame[:, :, 1], (16, 9), interpolation=cv2.INTER_AREA).astype(np.int16)
        previous, self._last_thumb = self._last_thumb, thumb
        if previous is None or previous.shape != thumb.shape:
            return True, True
        delta = np.abs(thumb - previous)
        mean_d, max_d = float(np.mean(delta)), float(np.max(delta))
        t = self.tuning
        return (
            mean_d > t.qr_mean_delta or max_d > t.qr_max_delta,
            mean_d > t.document_mean_delta or max_d > t.document_max_delta,
        )

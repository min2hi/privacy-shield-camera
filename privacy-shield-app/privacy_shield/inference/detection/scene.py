"""Cheap global scene-change signal used to throttle expensive heuristic stages."""

from __future__ import annotations

import cv2
import numpy as np

from privacy_shield.inference.detection.tuning import SceneChangeTuning


class SceneChangeMonitor:
    def __init__(self, tuning: SceneChangeTuning) -> None:
        self.tuning = tuning
        self._qr_ref: np.ndarray | None = None
        self._doc_ref: np.ndarray | None = None
        self._active_ref: np.ndarray | None = None
        self.active_changed: bool = True

    def reset(self) -> None:
        self._qr_ref = None
        self._doc_ref = None
        self._active_ref = None
        self.active_changed = True

    def update(self, frame: np.ndarray) -> tuple[bool, bool]:
        """Return ``(qr_scene_changed, document_scene_changed)`` against each stage's last reference frame."""
        thumb = cv2.resize(frame, (16, 9), interpolation=cv2.INTER_AREA).astype(np.int16)
        t = self.tuning

        if self._qr_ref is None or self._qr_ref.shape != thumb.shape:
            qr_changed = True
        else:
            qr_delta = np.abs(thumb - self._qr_ref)
            qr_changed = float(np.mean(qr_delta)) > t.qr_mean_delta or float(np.max(qr_delta)) > t.qr_max_delta
        if qr_changed:
            self._qr_ref = thumb

        if self._doc_ref is None or self._doc_ref.shape != thumb.shape:
            doc_changed = True
        else:
            doc_delta = np.abs(thumb - self._doc_ref)
            doc_changed = (
                float(np.mean(doc_delta)) > t.document_mean_delta
                or float(np.max(doc_delta)) > t.document_max_delta
            )
        if doc_changed:
            self._doc_ref = thumb

        if self._active_ref is None or self._active_ref.shape != thumb.shape:
            active_changed = True
        else:
            active_delta = np.abs(thumb - self._active_ref)
            active_changed = float(np.max(active_delta)) > t.active_recovery_max_delta
        if active_changed or doc_changed:
            self._active_ref = thumb
        self.active_changed = active_changed or doc_changed

        return qr_changed, doc_changed

"""Qt thread adapter for a camera session."""

from threading import Lock

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from privacy_shield.camera.session import CameraSession


def _bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()


class CameraWorker(QThread):
    frame_ready = Signal()
    camera_error = Signal(str)
    enroll_result = Signal(bool, str)
    enroll_preview = Signal(QImage, str)

    def __init__(self, pipeline, device_index, selected_classes, *, source=None):
        super().__init__()
        self.source = source
        self._frame_lock = Lock()
        self._pending_frame = None
        self.session = CameraSession(
            pipeline, device_index, selected_classes,
            capture_factory=(lambda _: source.inbox) if source is not None else None,
            on_frame=self._emit_frame,
            on_camera_error=self.camera_error.emit,
            on_enrollment=self.enroll_result.emit,
            on_enrollment_frame=self._emit_enrollment_frame,
        )

    @property
    def running(self):
        return self.session.running

    @property
    def device_index(self):
        return self.session.device_index

    @property
    def policy_revision(self):
        return self.session.policy_revision

    @property
    def output_status(self):
        return self.session.output.status

    def update_config(self, **changes):
        self.session.update_config(**changes)

    def begin_enrollment(self):
        self.session.begin_enrollment()

    def request_pose_enrollment(self, pose):
        self.session.request_pose_enrollment(pose)

    def finish_enrollment(self, *, save):
        return self.session.finish_enrollment(save=save)

    def delete_face_template(self):
        return self.session.delete_face_template()

    def run(self):
        try:
            self.session.run()
        finally:
            # Release callbacks that reference this Qt object before it is deleted.
            self.session.on_frame = None
            self.session.on_camera_error = None
            self.session.on_enrollment = None
            self.session.on_enrollment_frame = None

    def stop(self):
        self.session.stop()
        if self.source is not None:
            self.source.inbox.release()

    def _emit_frame(self, frame, metrics):
        image = _bgr_to_qimage(frame) if metrics["state"] == "protected" else QImage()
        with self._frame_lock:
            notify = self._pending_frame is None
            self._pending_frame = (image, metrics)
        if notify:
            self.frame_ready.emit()

    def _emit_enrollment_frame(self, frame, hint):
        self.enroll_preview.emit(_bgr_to_qimage(frame), hint)

    def take_frame(self):
        with self._frame_lock:
            pending, self._pending_frame = self._pending_frame, None
        return pending

"""Capture the selected Qt camera into a bounded inbox for the processing thread."""

from __future__ import annotations

import hashlib
import re
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, Qt, Slot
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QVideoFrame, QVideoSink

_CLOCKWISE_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}
_MIRRORED_CAMERA_INTERFACES = re.compile(rb"(?:^|[\\#])vid_13d3&pid_54b6&mi_00(?:[\\#]|$)", re.IGNORECASE)
_VIRTUAL_CAMERA_PATTERNS = re.compile(
    r"(?:virtual\s*camera|obs[\s\-_]*virtual|unity\s*video\s*capture|unitycapture|"
    r"v4l2loopback|manycam|droidcam\s*virtual|iriun|snap\s*camera)",
    re.IGNORECASE,
)


def camera_id(device) -> str:
    return hashlib.sha256(bytes(device.id())).hexdigest()


def is_virtual_camera_device(device) -> bool:
    if device is None:
        return False
    name = device.description() if hasattr(device, "description") else ""
    raw_id = bytes(device.id()).decode("latin-1", errors="ignore") if hasattr(device, "id") else ""
    return bool(_VIRTUAL_CAMERA_PATTERNS.search(name) or _VIRTUAL_CAMERA_PATTERNS.search(raw_id))


def default_horizontal_flip(device) -> bool:
    # This Sonix integrated webcam was verified to deliver horizontally reversed text.
    return device is not None and _MIRRORED_CAMERA_INTERFACES.search(bytes(device.id())) is not None


class VideoInbox:
    def __init__(self):
        self._condition = threading.Condition()
        self._pending = None
        self._closed = False
        self.captured_at = None
        self.rotation = 0

    def receive(self, frame: QVideoFrame):
        if not frame.isValid():
            return
        with self._condition:
            if not self._closed:
                self._pending = (QVideoFrame(frame), time.perf_counter())
                self._condition.notify()

    def isOpened(self):
        with self._condition:
            return not self._closed

    def set(self, _property, _value):
        # The camera format is selected before the source starts.
        return False

    def read(self):
        with self._condition:
            self._condition.wait_for(lambda: self._pending is not None or self._closed, timeout=0.2)
            available, self._pending = self._pending, None
        if available is None:
            self.captured_at = None
            return False, None
        frame, self.captured_at = available
        # Qt applies the surface layout in toImage(), including sensor correction.
        # Apply the remaining rotation and skip the selfie mirror used for display.
        rotation = frame.rotation() if hasattr(frame, "rotation") else frame.rotationAngle()
        self.rotation = rotation.value
        image = frame.toImage().convertToFormat(QImage.Format.Format_BGR888)
        if image.isNull():
            return False, None
        rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape((image.height(), image.bytesPerLine()))
        pixels = rows[:, :image.width() * 3].reshape((image.height(), image.width(), 3))
        if self.rotation in _CLOCKWISE_ROTATIONS:
            return True, cv2.rotate(pixels, _CLOCKWISE_ROTATIONS[self.rotation])
        return True, pixels.copy()

    def release(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()


class QtCameraSource(QObject):
    def __init__(self, device, config, parent=None):
        super().__init__(parent)
        self.default_horizontal_flip = default_horizontal_flip(device)
        self.inbox = VideoInbox()
        self._stopped = False
        self.camera = QCamera(device, self)
        self.session = QMediaCaptureSession(self)
        self.sink = QVideoSink(self)
        self.sink.videoFrameChanged.connect(self._receive, Qt.ConnectionType.DirectConnection)
        width = config.get("camera.width", 1280)
        height = config.get("camera.height", 720)
        fps = config.get("camera.fps", 30)
        formats = device.videoFormats()
        if formats:
            preferred = min(
                formats, key=lambda fmt: (
                    max(0.0, fps - 0.5 - fmt.maxFrameRate()),
                    abs(width - fmt.resolution().width()) + abs(height - fmt.resolution().height()),
                    abs(fps - round(fmt.maxFrameRate())),
                ),
            )
            self.camera.setCameraFormat(preferred)
        self.session.setCamera(self.camera)
        self.session.setVideoSink(self.sink)

    @Slot(QVideoFrame)
    def _receive(self, frame):
        self.inbox.receive(frame)

    def start(self):
        self.camera.start()

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        self.inbox.release()
        self.session.setVideoSink(None)  # type: ignore[arg-type]  # Qt accepts nullptr to detach
        self.camera.stop()

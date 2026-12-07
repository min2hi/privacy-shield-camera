"""Virtual camera adapter that only accepts already-processed frames."""

from __future__ import annotations

import time
from collections.abc import Callable
from types import TracebackType
from typing import Any

import cv2
import numpy as np


def fit_processed_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Fit an upright, protected frame into the negotiated output size."""
    source_height, source_width = frame.shape[:2]
    if (source_width, source_height) == (width, height):
        return frame
    scale = min(width / source_width, height / source_height)
    fitted_width = max(1, round(source_width * scale))
    fitted_height = max(1, round(source_height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    fitted = cv2.resize(frame, (fitted_width, fitted_height), interpolation=interpolation)
    extra_width, extra_height = width - fitted_width, height - fitted_height
    if not (extra_width or extra_height):
        return fitted
    left, top = extra_width // 2, extra_height // 2
    return cv2.copyMakeBorder(
        fitted, top, extra_height - top, left, extra_width - left, cv2.BORDER_CONSTANT, value=0,
    )


class VirtualCameraOutput:
    width: int
    height: int
    fps: float
    backend: Any
    camera: Any

    def __init__(
        self,
        width: int | float,
        height: int | float,
        fps: int | float,
        backend: Any = None,
        *,
        backend_name: str | None = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.backend = backend
        self.backend_name = backend_name
        self.camera = None

    @property
    def device_name(self) -> str | None:
        return self.camera.device if self.camera is not None else None

    def open(self) -> None:
        if self.camera is not None:
            return
        if self.backend is None:
            import pyvirtualcam

            self.backend = pyvirtualcam
        choices = {"backend": self.backend_name} if self.backend_name is not None else {}
        self.camera = self.backend.Camera(
            width=self.width,
            height=self.height,
            fps=self.fps,
            fmt=self.backend.PixelFormat.RGB,
            **choices,
        )

    def send_bgr(self, processed_frame: np.ndarray) -> None:
        self._send_frame(processed_frame)

    def send_before(
        self, processed_frame: np.ndarray, deadline: float, *, is_current: Callable[[], bool] | None = None,
    ) -> bool:
        return self._send_frame(processed_frame, deadline, is_current)

    def _send_frame(
        self, processed_frame: np.ndarray, deadline: float | None = None, is_current: Callable[[], bool] | None = None,
    ) -> bool:
        if self.camera is None:
            raise RuntimeError("Virtual camera is not open")
        processed_frame = fit_processed_frame(processed_frame, self.width, self.height)
        rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        if deadline is not None and time.perf_counter() >= deadline:
            return False
        if is_current is not None and not is_current():
            return False
        self.camera.send(rgb_frame)
        return True

    def close(self) -> None:
        camera, self.camera = self.camera, None
        if camera is not None:
            camera.close()

    def __enter__(self) -> VirtualCameraOutput:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


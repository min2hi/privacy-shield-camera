from __future__ import annotations

import multiprocessing
import time

import cv2
import numpy as np
import pytest
from privacy_shield.camera import output_process
from privacy_shield.camera.virtual_output import VirtualCameraOutput


class FakeCamera:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.frames = []
        self.closed = False
        self.device = "Test virtual camera"

    def send(self, frame):
        self.frames.append(frame.copy())

    def sleep_until_next_frame(self):
        pass

    def close(self):
        self.closed = True


class FakeBackend:
    class PixelFormat:
        RGB = "rgb"

    def __init__(self):
        self.created = None

    def Camera(self, **kwargs):
        self.created = FakeCamera(**kwargs)
        return self.created


def test_virtual_camera_converts_processed_bgr_to_rgb_and_closes():
    backend = FakeBackend()
    output = VirtualCameraOutput(4, 3, 30, backend=backend)
    output.open()
    processed = np.zeros((3, 4, 3), dtype=np.uint8)
    processed[0, 0] = [10, 20, 30]
    output.send_bgr(processed)

    assert backend.created.frames[0][0, 0].tolist() == [30, 20, 10]
    output.close()
    assert backend.created.closed


def test_virtual_camera_selects_explicit_backend_and_reports_device():
    backend = FakeBackend()
    output = VirtualCameraOutput(4, 3, 30, backend=backend, backend_name="obs")
    with output:
        assert backend.created.kwargs["backend"] == "obs"
        assert output.device_name == "Test virtual camera"
    assert output.device_name is None


def test_virtual_camera_preserves_portrait_proportions_and_left_to_right_order():
    backend = FakeBackend()
    processed = np.empty((4, 2, 3), dtype=np.uint8)
    processed[:, 0] = [0, 0, 255]
    processed[:, 1] = [255, 0, 0]
    with VirtualCameraOutput(8, 4, 30, backend=backend) as output:
        output.send_bgr(processed)

    frame, = backend.created.frames
    assert frame.shape == (4, 8, 3)
    assert not frame[:, :3].any() and not frame[:, 5:].any()
    assert frame[0, 3].tolist() == [255, 0, 0]
    assert frame[0, 4].tolist() == [0, 0, 255]


def _stall_after_open(connection, _buffer, _width, _height, _fps, _backend, generation_source):
    connection.send((True, "Test camera"))
    assert connection.recv() == ("frame", None, None)
    assert generation_source.value == 1
    time.sleep(10)


def test_virtual_camera_process_terminates_on_native_timeout(monkeypatch):
    monkeypatch.setattr(output_process, "_camera_process", _stall_after_open)
    camera = output_process.ProcessVirtualCameraOutput(4, 3, 30)
    camera.bind_generation(multiprocessing.get_context("spawn").RawValue("Q", 1))
    camera.open()
    child_id = camera._process.pid
    with pytest.raises(TimeoutError, match="did not respond"):
        camera.send_bgr(np.zeros((3, 4, 3), dtype=np.uint8))
    assert child_id not in {child.pid for child in multiprocessing.active_children()}
    assert camera.device_name is None
    camera.close()


def test_native_worker_checks_deadline_and_policy_after_color_conversion(monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(
        output_process,
        "VirtualCameraOutput",
        lambda width, height, fps, **_: VirtualCameraOutput(width, height, fps, backend=backend),
    )
    now = time.perf_counter()
    generation_source = multiprocessing.get_context("spawn").RawValue("Q", 1)
    original_convert = cv2.cvtColor
    conversions = 0

    def convert_and_invalidate(frame, code):
        nonlocal conversions
        conversions += 1
        if conversions == 2:
            generation_source.value = 2
        return original_convert(frame, code)

    monkeypatch.setattr(cv2, "cvtColor", convert_and_invalidate)

    class Connection:
        def __init__(self):
            self.commands = iter([
                ("frame", now - 1, 1), ("frame", now + 5, 1), ("frame", now + 5, 2), ("close", None, None),
            ])
            self.replies = []

        def recv(self):
            return next(self.commands)

        def send(self, value):
            self.replies.append(value)

        def close(self):
            pass

    connection = Connection()
    output_process._camera_process(connection, bytearray(36), 4, 3, 30, None, generation_source)

    assert connection.replies == [(True, "Test virtual camera"), (True, False), (True, False), (True, True), (True, None)]
    assert len(backend.created.frames) == 1
    assert backend.created.closed

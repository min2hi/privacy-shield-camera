from __future__ import annotations

import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from privacy_shield.camera.session import CameraSession
from privacy_shield.storage.config import APP_ROOT


class FakeConfig:
    values = {
        "camera.width": 8,
        "camera.height": 6,
        "camera.fps": 30,
        "camera.max_read_failures": 2,
        "camera.read_retry_delay_ms": 1,
        "camera.max_frame_age_ms": 200,
        "output.virtual_camera.enabled": False,
    }

    def get(self, key, default=None):
        return self.values.get(key, default)


class FakePipeline:
    face_rec_enabled = True
    mask_owner_face = True
    mask_strangers_face = True

    def __init__(self):
        self.config = FakeConfig()
        self.masker = type("MaskerFixture", (), {"override_mask_mode": None})()
        self.reset_count = 0

    @staticmethod
    def privacy_screen(frame, reason):
        return np.zeros_like(frame)

    def process_frame(self, frame, selected_classes=None):
        return frame + 1, {
            "fps": 30.0,
            "latency_ms": 1.0,
            "detected_count": 0,
            "detections": [],
            "state": "protected",
        }

    def reset_tracking(self):
        self.reset_count += 1


class FakeCapture:
    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def set(self, *_args):
        return True

    def read(self):
        if self.frames:
            return True, self.frames.pop(0).copy()
        return False, None

    def release(self):
        self.released = True


def test_paused_worker_emits_privacy_screen_not_raw_frame():
    raw = np.full((6, 8, 3), 177, dtype=np.uint8)
    capture = FakeCapture([raw])
    pipeline = FakePipeline()
    worker = CameraSession(
        pipeline,
        capture_factory=lambda _index: capture,
        sleep_fn=lambda _seconds: None,
    )
    worker.safe_mode_active = False
    emitted = []
    worker.on_frame = lambda image, metrics: emitted.append((image.copy(), metrics))

    worker.run()

    assert emitted[0][1]["state"] == "paused_safe"
    image = emitted[0][0]
    assert not image.any()
    assert capture.released
    assert pipeline.reset_count == 1


def test_disconnect_is_bounded_and_emits_error_screen():
    capture = FakeCapture([])
    pipeline = FakePipeline()
    worker = CameraSession(
        pipeline,
        capture_factory=lambda _index: capture,
        sleep_fn=lambda _seconds: None,
    )
    emitted = []
    errors = []
    worker.on_frame = lambda image, metrics: emitted.append(metrics)
    worker.on_camera_error = errors.append

    worker.run()

    assert emitted[-1]["state"] == "error"
    assert emitted[-1]["error"] == "camera disconnected"
    assert errors == ["Camera mất kết nối"]
    assert capture.released


def test_update_config_and_get_config():
    worker = CameraSession(FakePipeline())
    worker.update_config(
        safe_mode=False,
        override_mask="solid_mask",
        selected_classes=["screen", "credit_card"],
    )
    safe_mode, override_mask, classes = worker._get_config()
    assert safe_mode is False
    assert override_mask == "solid_mask"
    assert classes == ["screen", "credit_card"]

    worker.update_config(safe_mode=True)
    safe_mode, override_mask, classes = worker._get_config()
    assert safe_mode is True
    assert override_mask == "solid_mask"
    assert classes == ["screen", "credit_card"]


def test_stop_sets_running_false_without_releasing_capture():
    capture = FakeCapture([])
    worker = CameraSession(FakePipeline(), capture_factory=lambda _idx: capture)
    worker.stop()
    assert worker.running is False
    assert capture.released is False


class RecordingOutput:
    def __init__(self):
        self.frames = []
        self.closed = False
        self.sent_live = threading.Event()
        self.sent_cover_after_live = threading.Event()

    def open(self):
        pass

    def send_bgr(self, frame):
        self.frames.append(frame.copy())
        if frame.any():
            self.sent_live.set()
        elif self.sent_live.is_set():
            self.sent_cover_after_live.set()

    def close(self):
        self.closed = True


def test_policy_change_while_processing_covers_in_flight_frame():
    raw = np.full((6, 8, 3), 177, dtype=np.uint8)
    capture = FakeCapture([raw, raw])
    output = RecordingOutput()
    pipeline = FakePipeline()
    worker = CameraSession(pipeline, virtual_output=output, capture_factory=lambda _: capture)
    process = pipeline.process_frame

    def pause_in_flight(frame, selected_classes):
        worker.update_config(safe_mode=False)
        return process(frame, selected_classes)

    pipeline.process_frame = pause_in_flight
    worker.run()

    assert worker.output.status[0] == "stopped"
    assert output.closed
    assert output.frames
    assert all(not frame.any() for frame in output.frames)


@pytest.mark.parametrize(("rotation", "flipped", "shape", "masked"), [
    (0, False, (6, 8), (slice(1, 4), slice(2, 5))),
    (90, False, (8, 6), (slice(2, 5), slice(3, 6))),
    (180, False, (6, 8), (slice(3, 6), slice(4, 7))),
    (270, False, (8, 6), (slice(4, 7), slice(1, 4))),
    (0, True, (6, 8), (slice(1, 4), slice(3, 7))),
    (90, True, (8, 6), (slice(2, 5), slice(0, 4))),
])
def test_fixed_zone_is_opaque_on_preview_and_output_and_disconnect_covers(rotation, flipped, shape, masked):
    raw = np.full((*shape, 3), 177, dtype=np.uint8)
    raw[:, 0] = 91
    capture = FakeCapture([raw])
    capture.rotation = rotation
    output = RecordingOutput()
    worker = CameraSession(
        FakePipeline(), virtual_output=output, capture_factory=lambda _: capture,
    )
    worker.update_config(fixed_zones=[(0.25, 1 / 6, 0.5, 0.5)], flip_horizontal=flipped)
    previews = []

    def preview(image, metrics):
        previews.append(image.copy())
        if metrics["state"] == "protected":
            assert metrics["source_rotation"] == rotation
            assert metrics["source_flipped"] is flipped
            assert output.sent_live.wait(2)

    worker.on_frame = preview
    worker.run()

    assert worker.output.status[0] == "stopped"
    live = [frame for frame in output.frames if frame.any()]
    expected = (raw[:, ::-1] if flipped else raw) + 1
    expected[masked] = 0
    np.testing.assert_array_equal(live[0], expected)
    np.testing.assert_array_equal(previews[0], expected)
    assert output.sent_cover_after_live.is_set()
    assert not output.frames[-1].any()


def test_slow_processing_sends_cover_instead_of_old_frame():
    raw = np.full((6, 8, 3), 177, dtype=np.uint8)
    output = RecordingOutput()
    capture = FakeCapture([raw])
    capture.captured_at = time.perf_counter() - 1
    pipeline = FakePipeline()
    worker = CameraSession(
        pipeline, virtual_output=output, capture_factory=lambda _: capture,
        sleep_fn=lambda _: None,
    )
    preview_states = []
    worker.on_frame = lambda _, metrics: preview_states.append(metrics["state"])
    worker.run()

    assert preview_states[0] == "degraded"
    assert all(not frame.any() for frame in output.frames)


@pytest.mark.parametrize("request_cover", [True, False])
def test_output_covers_even_while_capture_read_is_stalled(request_cover):
    output = RecordingOutput()
    reading, unblock = threading.Event(), threading.Event()

    class StalledCapture(FakeCapture):
        def read(self):
            if self.frames:
                return super().read()
            reading.set()
            unblock.wait(5)
            return False, None

    capture = StalledCapture([np.full((6, 8, 3), 177, dtype=np.uint8)])
    session = CameraSession(FakePipeline(), virtual_output=output, capture_factory=lambda _: capture)
    worker = threading.Thread(target=session.run)
    worker.start()
    try:
        assert reading.wait(1)
        assert output.sent_live.wait(1)
        if request_cover:
            session.update_config(safe_mode=False)
        assert output.sent_cover_after_live.wait(1)
        assert not unblock.is_set()
    finally:
        session.stop()
        unblock.set()
        worker.join(2)
        assert not worker.is_alive()


def test_pause_updates_policy_without_waiting_for_an_in_flight_send():
    sending, unblock, applied = threading.Event(), threading.Event(), threading.Event()

    class StalledOutput(RecordingOutput):
        def send_bgr(self, frame):
            if frame.any():
                sending.set()
                unblock.wait(5)
            super().send_bgr(frame)

    output = StalledOutput()
    session = CameraSession(FakePipeline(), virtual_output=output)
    session.output.configure(0, enabled=True)
    session.output.submit(np.full((6, 8, 3), 177, dtype=np.uint8), 0, time.perf_counter())

    def pause():
        session.update_config(safe_mode=False)
        applied.set()

    action = threading.Thread(target=pause)
    try:
        assert sending.wait(1)
        action.start()
        assert applied.wait(0.25)
        assert session.output.status[0] == "cover_pending"
        unblock.set()
        assert output.sent_cover_after_live.wait(1)
    finally:
        unblock.set()
        if action.ident is not None:
            action.join(1)
        session.stop()
        session.output.wait_closed(2)


def test_publisher_sends_cover_if_backend_declines_expired_frame():
    declined = threading.Event()
    covered = threading.Event()

    class ExpiringOutput(RecordingOutput):
        def send_before(self, _frame, deadline):
            assert deadline > time.perf_counter()
            declined.set()
            return False

        def send_bgr(self, frame):
            super().send_bgr(frame)
            if declined.is_set():
                covered.set()

    output = ExpiringOutput()
    session = CameraSession(FakePipeline(), virtual_output=output)
    session.output.configure(0, enabled=True)
    try:
        session.output.submit(np.ones((6, 8, 3), dtype=np.uint8), 0, time.perf_counter())
        assert covered.wait(1)
        assert all(not frame.any() for frame in output.frames)
    finally:
        session.stop()
        session.output.wait_closed(2)


@pytest.mark.parametrize("invalidation", ["pause", "rule", "orientation", "source_failure"])
def test_queued_live_frame_is_dropped_when_output_is_invalidated(monkeypatch, invalidation):
    selected, resume, covered = threading.Event(), threading.Event(), threading.Event()

    class CoverOutput(RecordingOutput):
        def send_bgr(self, frame):
            super().send_bgr(frame)
            if selected.is_set() and not frame.any():
                covered.set()

    output = CoverOutput()
    session = CameraSession(FakePipeline(), virtual_output=output)
    send_live = session.output._send_live

    def hold_before_send(adapter, frame, deadline, generation):
        selected.set()
        assert resume.wait(2)
        return send_live(adapter, frame, deadline, generation)

    monkeypatch.setattr(session.output, "_send_live", hold_before_send)
    session.output.configure(0, enabled=True)
    try:
        session.output.submit(np.ones((6, 8, 3), dtype=np.uint8), 0, time.perf_counter())
        assert selected.wait(1)
        if invalidation == "pause":
            session.update_config(safe_mode=False)
        elif invalidation == "rule":
            session.update_config(fixed_zones=[(0, 0, 0.5, 0.5)])
        elif invalidation == "orientation":
            session.update_config(flip_horizontal=True)
        else:
            session.output.submit(None, 0, time.perf_counter())
        resume.set()
        assert covered.wait(1)
        assert all(not frame.any() for frame in output.frames)
    finally:
        resume.set()
        session.stop()
        session.output.wait_closed(2)


def test_stop_before_publisher_opens_finishes_with_stopped_status(monkeypatch):
    session = CameraSession(FakePipeline())
    waiting, resume = threading.Event(), threading.Event()
    target = session.output._run

    def delayed_start():
        waiting.set()
        resume.wait(2)
        target()

    monkeypatch.setattr(session.output, "_run", delayed_start)
    session.output.configure(0, enabled=True)
    try:
        assert waiting.wait(1)
        session.stop()
    finally:
        resume.set()
        session.output.wait_closed(2)
    assert session.output.status == ("stopped", "")


def test_old_cover_acknowledgement_does_not_clear_a_new_cover_request():
    sending, release = threading.Event(), threading.Event()

    class DelayedFirstCover(RecordingOutput):
        def send_bgr(self, frame):
            if not self.frames:
                sending.set()
                release.wait(2)
            super().send_bgr(frame)

    output = DelayedFirstCover()
    session = CameraSession(FakePipeline(), virtual_output=output)
    session.output.configure(0, enabled=True)
    try:
        assert sending.wait(1)
        session.update_config(safe_mode=False)
        session.update_config(safe_mode=True)
        live = np.ones((6, 8, 3), dtype=np.uint8)
        session.output.submit(live, session.policy_revision, time.perf_counter())
        release.set()
        assert output.sent_live.wait(1)
        assert not output.frames[0].any()
        assert not output.frames[1].any()
        assert output.frames[2].any()
    finally:
        release.set()
        session.stop()
        session.output.wait_closed(2)


def test_capture_and_benchmark_dependencies_do_not_import_qt():
    subprocess.run(
        [sys.executable, "-c", """
import sys
from types import SimpleNamespace
from privacy_shield.bootstrap import build_pipeline
from privacy_shield.camera.capture import DemoVideoCapture
from privacy_shield.camera.session import CameraSession
assert not any(name == 'PySide6' or name.startswith('PySide6.') for name in sys.modules)
"""],
        cwd=APP_ROOT, check=True, capture_output=True,
    )


class TestThreadSafeConfig:
    """Apply pending camera settings to a session."""

    def _make_worker(self):
        config = SimpleNamespace(
            get=lambda key, default=None: {
                "camera.width": 640,
                "camera.height": 480,
                "camera.fps": 30,
                "camera.max_read_failures": 30,
                "camera.read_retry_delay_ms": 30,
                "output.virtual_camera.enabled": False,
            }.get(key, default),
            resolve_path=lambda key, default=None: default,
        )
        pipeline = SimpleNamespace(
            config=config,
            detector=SimpleNamespace(confidence=0.25, supported_class_names={"cell phone"}),
            face_recognizer=SimpleNamespace(registered_embeddings=[], detect_faces=lambda f: []),
            masker=SimpleNamespace(override_mask_mode=None),
            mask_owner_face=True,
            mask_strangers_face=False,
            process_frame=lambda f, **kw: (
                f,
                {
                    "fps": 30,
                    "latency_ms": 1,
                    "detected_count": 0,
                    "detections": [],
                    "state": "protected",
                },
            ),
            privacy_screen=lambda f, reason: np.zeros_like(f),
            reset_tracking=lambda: None,
        )
        return CameraSession(pipeline, device_index=0)

    def test_update_config_confidence(self):
        worker = self._make_worker()
        worker.update_config(confidence=0.5)
        # Confidence is pending, applied during _get_config
        worker._get_config()
        assert worker.pipeline.detector.confidence == pytest.approx(0.5)

    def test_update_config_face_masking(self):
        worker = self._make_worker()
        worker.update_config(mask_owner_face=False, mask_strangers_face=True)
        worker._get_config()
        assert worker.pipeline.mask_owner_face is False
        assert worker.pipeline.mask_strangers_face is True

    def test_update_config_safe_mode(self):
        worker = self._make_worker()
        worker.update_config(safe_mode=False)
        safe_mode, _, _ = worker._get_config()
        assert safe_mode is False

    def test_update_config_selected_classes(self):
        worker = self._make_worker()
        worker.update_config(selected_classes=["cell phone", "id_card"])
        _, _, classes = worker._get_config()
        assert classes == ["cell phone", "id_card"]

    def test_update_config_override_mask_reset_to_none(self):
        worker = self._make_worker()
        worker.update_config(override_mask="solid_mask")
        _, override, _ = worker._get_config()
        assert override == "solid_mask"

        # Resetting back to Auto (None) must work thanks to _UNSET sentinel
        worker.update_config(override_mask=None)
        _, override, _ = worker._get_config()
        assert override is None

    def test_update_config_preset_fields_and_reset_tracking(self):
        worker = self._make_worker()
        worker.pipeline.masker.default_mask_mode = "mosaic"
        worker.pipeline.masker.expand_ratio = 0.15
        worker.pipeline.smoothing = SimpleNamespace(hold_frames=5)
        reset_calls = []
        worker.pipeline.reset_tracking = lambda: reset_calls.append(True)

        worker.update_config(
            default_mask_mode="solid_mask",
            expand_ratio=0.25,
            hold_frames=8,
            reset_tracking=True,
        )
        worker._get_config()
        assert worker.pipeline.masker.default_mask_mode == "solid_mask"
        assert worker.pipeline.masker.expand_ratio == pytest.approx(0.25)
        assert worker.pipeline.smoothing.hold_frames == 8
        assert len(reset_calls) == 1

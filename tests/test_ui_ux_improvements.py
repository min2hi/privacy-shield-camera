"""Regression tests for UI and UX fixes across desktop and enrollment flows."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

PySide6 = pytest.importorskip("PySide6")

from privacy_shield.camera.session import CameraSession  # noqa: E402
from privacy_shield.desktop.enrollment_dialog import FaceEnrollmentDialog  # noqa: E402
from privacy_shield.desktop.main_window import MainWindow  # noqa: E402
from privacy_shield.inference.face_recognizer import FaceRecognizer  # noqa: E402
from privacy_shield.storage.config import APP_ROOT, ConfigLoader  # noqa: E402

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF]"
)


class _StubPipeline:
    face_rec_enabled = True

    def __init__(self, config):
        self.config = config
        self.detector = SimpleNamespace(
            confidence=0.25,
            supported_class_names={"cell phone", "qr_code"},
            experimental_class_names=set(),
            manifest=None,
        )
        self.face_recognizer = SimpleNamespace(
            registered_embeddings=[],
            verification_enabled=True,
            delete_registered_faces=lambda: True,
        )
        self.masker = SimpleNamespace(
            override_mask_mode=None,
            default_mask_mode="mosaic",
            expand_ratio=0.15,
        )
        self.smoothing = SimpleNamespace(hold_frames=5)
        self.mask_owner_face = True
        self.mask_strangers_face = True

    @staticmethod
    def privacy_screen(frame, _reason):
        return np.zeros_like(frame)

    def reset_tracking(self):
        pass


def _make_window(tmp_path, **kwargs):
    from PySide6.QtCore import QSettings

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipeline = kwargs.pop("pipeline", None) or _StubPipeline(config)
    settings = QSettings(str(tmp_path / "ux.ini"), QSettings.Format.IniFormat)
    return MainWindow(config, pipeline, settings=settings, **kwargs)


def test_unmirrored_enrollment_head_pose_and_preview_callback():
    rec = SimpleNamespace()
    rec.estimate_head_pose = FaceRecognizer.estimate_head_pose.__get__(rec)

    # In an unmirrored camera frame, turning the user's head to THEIR physical left
    # moves their nose toward the right side of the image (near x_max=200).
    face = np.zeros(15, dtype=np.float32)
    face[4], face[5] = 100, 100
    face[6], face[7] = 200, 100
    face[8], face[9] = 195, 140
    face[11], face[13] = 180, 180

    assert rec.estimate_head_pose(face, mirrored=False) == 1
    face[8] = 105
    assert rec.estimate_head_pose(face, mirrored=False) == 2

    # CameraSession during enrollment emits local preview frames while keeping output covered
    enrolled_poses = []
    preview_frames = []

    class EnrollFaceRec:
        registered_embeddings = []

        def begin_enrollment(self):
            pass

        def finish_enrollment(self, *, save):
            return save

        def detect_faces(self, _frame):
            f = face.copy()
            f[8] = 195  # User turned physically left in unmirrored camera frame
            return [{"bbox": [60, 40, 140, 140], "face_object": f}]

        def estimate_head_pose(self, shape, *, mirrored=True):
            return rec.estimate_head_pose(shape, mirrored=mirrored)

        def register_face_pose(self, _frame, _bbox, pose, *, face_object=None):
            enrolled_poses.append(pose)
            return True

    cfg = SimpleNamespace(
        get=lambda k, d=None: {"camera.width": 320, "camera.height": 240, "camera.fps": 30}.get(k, d)
    )
    pipe = SimpleNamespace(
        config=cfg,
        face_rec_enabled=True,
        mask_owner_face=True,
        mask_strangers_face=True,
        face_recognizer=EnrollFaceRec(),
        masker=SimpleNamespace(override_mask_mode=None),
        privacy_screen=lambda f, _r: np.zeros_like(f),
        process_frame=lambda f, **_kw: (f, {"state": "protected", "fps": 30.0, "latency_ms": 1.0, "detected_count": 0, "detections": []}),
        reset_tracking=lambda: None,
    )
    frames = [np.full((240, 320, 3), 120, dtype=np.uint8)]
    cap = SimpleNamespace(
        isOpened=lambda: True,
        set=lambda *_a: True,
        read=lambda: (True, frames.pop(0)) if frames else (False, None),
        release=lambda: None,
    )
    results = []
    session = CameraSession(
        pipe,
        capture_factory=lambda _: cap,
        sleep_fn=lambda _: None,
        on_enrollment=lambda ok, msg: results.append((ok, msg)),
        on_enrollment_frame=lambda img, status: preview_frames.append((img, status)),
    )
    session.safe_mode_active = False
    session.begin_enrollment()
    session.request_pose_enrollment(1)  # Step 2: Nghiêng Trái
    session.run()

    assert enrolled_poses == [1]
    assert results and results[0][0] is True
    assert len(preview_frames) >= 1


def test_enrollment_and_reset_face_restore_previous_cover_state(tmp_path, qt_app, monkeypatch):
    window = _make_window(tmp_path, auto_start=False)
    try:
        fake_worker = SimpleNamespace(
            running=True,
            device_index="cam-1",
            output_status=("stopped", ""),
            update_config=lambda **_kw: None,
            delete_face_template=lambda: True,
            begin_enrollment=lambda: None,
            finish_enrollment=lambda *, save: True,
            enroll_result=SimpleNamespace(connect=lambda *_: None, disconnect=lambda *_: None),
            enroll_preview=SimpleNamespace(connect=lambda *_: None, disconnect=lambda *_: None),
            finished=SimpleNamespace(connect=lambda *_: None, disconnect=lambda *_: None),
        )
        window.worker = fake_worker
        window.cover_button.setEnabled(True)
        assert not window.cover_button.isChecked()

        monkeypatch.setattr(window, "_confirm_action", lambda *_a, **_kw: True)
        monkeypatch.setattr(FaceEnrollmentDialog, "exec", lambda self: 0)

        window.on_enroll_clicked()
        assert not window.cover_button.isChecked(), "Cover state must restore after enrollment closes"

        window.on_reset_face_clicked()
        assert not window.cover_button.isChecked(), "Cover state must restore after face deletion"

        # If user had manually enabled Cover before deleting, keep it covered
        window.cover_button.setChecked(True)
        window.on_reset_face_clicked()
        assert window.cover_button.isChecked()
    finally:
        window.worker = None
        window.close()
        qt_app.processEvents()


def test_switching_camera_preserves_active_virtual_camera_publishing(tmp_path, qt_app, monkeypatch):
    import privacy_shield.desktop.main_window as mw_mod

    started_publish_flags = []

    class FakeWorker:
        def __init__(self, *_a, **_kw):
            self.running = True
            self.source = None
            self.device_index = -1
            self.output_status = ("sending", "")
            self.frame_ready = SimpleNamespace(connect=lambda *_: None)
            self.camera_error = SimpleNamespace(connect=lambda *_: None)
            self._finished_cb = None
            self.finished = SimpleNamespace(connect=self._connect_finished)

        def _connect_finished(self, cb, *_a):
            self._finished_cb = cb

        def update_config(self, **kw):
            if "virtual_camera_enabled" in kw:
                started_publish_flags.append(kw["virtual_camera_enabled"])

        def start(self):
            pass

        def stop(self):
            self.running = False
            self.output_status = ("stopped", "")

        def wait(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr(mw_mod, "CameraWorker", FakeWorker)
    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        window.start_camera()
        window._render_output("sending")
        assert window.vcam_switch.isChecked()

        # Simulate camera switch / restart while virtual camera is actively sending
        first_worker = window.worker
        window.start_camera()
        assert window._restart_pending is True
        # Simulate Qt delivering worker.finished from first_worker
        window.sender = lambda: first_worker
        window._on_worker_finished()

        assert started_publish_flags[-1] is True, "New camera session must keep virtual camera publishing active"
    finally:
        window.worker = None
        window.close()
        qt_app.processEvents()


def test_fresh_launch_prefers_physical_camera_over_virtual_camera(tmp_path, qt_app, monkeypatch):
    from PySide6.QtMultimedia import QMediaDevices

    devices = [
        SimpleNamespace(id=lambda: b"sw#lenovo_vcam", description=lambda: "Lenovo Virtual Camera"),
        SimpleNamespace(id=lambda: b"sw#obs_vcam", description=lambda: "OBS Virtual Camera"),
        SimpleNamespace(id=lambda: b"usb#vid_13d3&pid_54b6", description=lambda: "Integrated Camera"),
    ]
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: devices)
    window = _make_window(tmp_path, auto_start=False)
    try:
        assert window.camera_combo.currentText() == "Integrated Camera"
        # Physical camera is listed before virtual cameras
        texts = [window.camera_combo.itemText(i) for i in range(window.camera_combo.count())]
        assert texts.index("Integrated Camera") < texts.index("Lenovo Virtual Camera")
    finally:
        window.close()
        qt_app.processEvents()


def test_dialogs_use_consistent_studio_theme_and_vietnamese_buttons(tmp_path, qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QDialogButtonBox

    worker = SimpleNamespace(
        begin_enrollment=lambda: None,
        request_pose_enrollment=lambda _idx: None,
        finish_enrollment=lambda *, save: True,
    )
    dialog = FaceEnrollmentDialog(worker)
    try:
        style = dialog.styleSheet()
        assert "#111b18" in style or "#182522" in style
        assert "#0e1116" not in style
        assert "3-POSE BIOMETRIC" not in [lbl.text() for lbl in dialog.findChildren(PySide6.QtWidgets.QLabel)]
        assert not (dialog.windowFlags() & Qt.WindowType.CustomizeWindowHint)
        assert hasattr(dialog, "preview_label")
        sample = QImage(160, 120, QImage.Format.Format_RGB888)
        sample.fill(0)
        dialog.on_preview_frame(sample, "Đã thấy khuôn mặt")
        assert not dialog.preview_label.pixmap().isNull()
        for lbl in dialog.findChildren(PySide6.QtWidgets.QLabel):
            assert not _EMOJI_RE.search(lbl.text())
    finally:
        dialog.close()

    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        zone_dialog = window._create_zone_dialog()
        box = zone_dialog.findChild(QDialogButtonBox)
        assert box.button(QDialogButtonBox.StandardButton.Save).text() == "Lưu"
        assert box.button(QDialogButtonBox.StandardButton.Cancel).text() == "Hủy"
        zone_dialog.close()
    finally:
        window.close()
        qt_app.processEvents()


def test_drawing_mode_escape_cancels_and_enroll_button_has_contextual_tooltip(tmp_path, qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        assert not window.enroll_button.isEnabled()
        assert window.enroll_button.toolTip() != ""

        window.draw_button.setEnabled(True)
        window.draw_button.setChecked(True)
        assert window.video_label._drawing is True

        event = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        window.keyPressEvent(event)
        assert window.draw_button.isChecked() is False
        assert window.video_label._drawing is False
    finally:
        window.close()
        qt_app.processEvents()


def test_confidence_reset_and_cover_button_disabled_when_camera_stopped(tmp_path, qt_app):
    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        assert not window.cover_button.isEnabled()

        window.conf_slider.setValue(80)
        assert "0.80" in window.conf_val_label.text()
        assert len(window.conf_val_label.text()) > 4  # Includes high-threshold note
        assert not _EMOJI_RE.search(window.conf_val_label.text())
        assert window.reset_conf_button.isEnabled()

        window.reset_conf_button.click()
        assert window.conf_slider.value() == 25
        assert not window.reset_conf_button.isEnabled()
    finally:
        window.close()
        qt_app.processEvents()


def test_clicking_publish_when_no_camera_selected_auto_selects_webcam_or_resets_button(
    tmp_path, qt_app, monkeypatch
):
    import privacy_shield.desktop.main_window as mw_mod
    from PySide6.QtMultimedia import QMediaDevices

    started = []

    class FakeWorker:
        def __init__(self, _pipeline, device, *_a, **_kw):
            self.running = True
            self.source = None
            self.device_index = device
            self.output_status = ("sending", "")
            self.frame_ready = SimpleNamespace(connect=lambda *_: None)
            self.camera_error = SimpleNamespace(connect=lambda *_: None)
            self.finished = SimpleNamespace(connect=lambda *_: None)

        def update_config(self, **kw):
            started.append((self.device_index, kw.get("virtual_camera_enabled")))

        def start(self):
            pass

        def stop(self):
            self.running = False

        def wait(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr(mw_mod, "CameraWorker", FakeWorker)
    monkeypatch.setattr(mw_mod, "QtCameraSource", lambda *_a, **_kw: SimpleNamespace(
        camera=SimpleNamespace(errorOccurred=SimpleNamespace(connect=lambda *_: None)),
        start=lambda: None,
        stop=lambda: None,
        deleteLater=lambda: None,
    ))

    # Case 1: Physical webcam exists, but combo was on 'Chọn camera' (index 0)
    devices = [
        SimpleNamespace(id=lambda: b"usb#vid_13d3&pid_54b6", description=lambda: "Integrated Camera"),
    ]
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: devices)
    window = _make_window(tmp_path, auto_start=False)
    try:
        window.camera_combo.setCurrentIndex(0)
        assert window.camera_combo.currentData() is None
        window.vcam_switch.click()
        assert window.camera_combo.currentText() == "Integrated Camera"
        assert started and started[-1][1] is True
    finally:
        window.worker = None
        window.close()
        qt_app.processEvents()

    # Case 2: No physical camera connected at all (even if virtual cameras exist) -> must NOT auto-select virtual cam
    virtual_only = [
        SimpleNamespace(id=lambda: b"sw#obs_vcam", description=lambda: "OBS Virtual Camera"),
    ]
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: virtual_only)
    (tmp_path / "empty").mkdir(exist_ok=True)
    window2 = _make_window(tmp_path / "empty", auto_start=False)
    try:
        assert window2.camera_combo.currentData() is None
        window2.vcam_switch.click()
        assert window2.camera_combo.currentData() is None
        assert not window2.vcam_switch.isChecked()
    finally:
        window2.close()
        qt_app.processEvents()


def test_disabled_cover_button_has_distinct_muted_style(tmp_path, qt_app):
    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        assert "QPushButton#cover_button:disabled" in window.styleSheet()
    finally:
        window.close()
        qt_app.processEvents()


def test_default_frame_age_budget_prevents_strobe_under_background_webrtc_load():
    import time

    from privacy_shield.camera.output_publisher import OutputPublisher

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    max_age = config.get("camera.max_frame_age_ms") / 1000.0
    assert max_age >= 0.75

    sent = []

    class Recorder:
        def open(self):
            pass

        def send_bgr(self, frame):
            sent.append("live" if np.any(frame) else "cover")

        def send_before(self, frame, deadline):
            if time.perf_counter() >= deadline:
                return False
            sent.append("live" if np.any(frame) else "cover")
            return True

        def close(self):
            pass

    cover = np.zeros((16, 16, 3), dtype=np.uint8)
    live = np.full((16, 16, 3), 180, dtype=np.uint8)
    pub = OutputPublisher(Recorder, cover, fps=30, max_age=max_age)
    pub.configure(0, enabled=True)
    try:
        # First live frame arrives, then subsequent frames take 210-260ms under Chrome WebRTC load
        t0 = time.perf_counter()
        pub.submit(live, 0, t0)
        time.sleep(0.04)
        sent.clear()
        for delay in (0.21, 0.25, 0.23):
            captured = time.perf_counter()
            time.sleep(delay)
            pub.submit(live, 0, captured)
        time.sleep(0.05)
        assert "live" in sent
        assert "cover" not in sent, f"Unexpected strobe cover frames during normal load: {sent}"
    finally:
        pub.shutdown()
        pub.wait_closed(2)


def test_disable_background_throttling_succeeds_on_windows():
    import os

    from privacy_shield.camera.output_process import disable_background_throttling

    result = disable_background_throttling()
    if os.name == "nt":
        assert result is True
    else:
        assert result is False


def test_face_recognizer_preloads_cuda_dlls_when_cuda_provider_present(tmp_path, monkeypatch):
    from shutil import copyfile

    import onnxruntime as ort

    for name in ("face_detection_yunet.onnx", "mobilefacenet.onnx"):
        copyfile(APP_ROOT / "models" / name, tmp_path / name)

    calls = []
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(ort, "preload_dlls", lambda: calls.append("preloaded"), raising=False)

    class StubSession:
        def __init__(self, *_a, **_kw):
            assert calls == ["preloaded"], "preload_dlls must run before InferenceSession"

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def get_outputs(self):
            return [SimpleNamespace(shape=[1, 512])]

    monkeypatch.setattr(ort, "InferenceSession", StubSession)
    FaceRecognizer(model_dir=tmp_path, registered_face_path=tmp_path / "face.npy")
    assert calls == ["preloaded"]


def test_camera_session_enforces_fail_closed_cover_during_enrollment_without_ui():
    face = np.zeros(15, dtype=np.float32)
    face[4], face[5] = 100, 100
    face[6], face[7] = 200, 100
    face[8], face[9] = 150, 140  # Frontal pose (pose == 0)
    face[11], face[13] = 180, 180

    class StubFaceRec:
        registered_embeddings = []

        def begin_enrollment(self):
            pass

        def finish_enrollment(self, *, save):
            return save

        def detect_faces(self, _frame):
            return [{"bbox": [60, 40, 140, 140], "face_object": face.copy()}]

        def estimate_head_pose(self, shape, *, mirrored=True):
            return FaceRecognizer.estimate_head_pose(self, shape, mirrored=mirrored)

        def register_face_pose(self, *_a, **_kw):
            return True

    sent_frames = []

    class SpyOutput:
        def open(self):
            pass

        def send_bgr(self, frame):
            sent_frames.append(bool(np.any(frame)))

        def close(self):
            pass

    cfg = SimpleNamespace(
        get=lambda k, d=None: {"camera.width": 320, "camera.height": 240, "camera.fps": 30}.get(k, d)
    )
    pipe = SimpleNamespace(
        config=cfg,
        face_rec_enabled=True,
        mask_owner_face=True,
        mask_strangers_face=False,
        face_recognizer=StubFaceRec(),
        masker=SimpleNamespace(override_mask_mode=None),
        privacy_screen=lambda f, _r: np.zeros_like(f),
        process_frame=lambda f, **_kw: (
            np.full_like(f, 200),
            {"state": "protected", "fps": 30.0, "latency_ms": 1.0, "detected_count": 0, "detections": []},
        ),
        reset_tracking=lambda: None,
    )
    frames = [np.full((240, 320, 3), 120, dtype=np.uint8)]
    cap = SimpleNamespace(
        isOpened=lambda: True,
        set=lambda *_a: True,
        read=lambda: (True, frames.pop(0)) if frames else (False, None),
        release=lambda: None,
    )
    published_states = []
    guides = []
    session = CameraSession(
        pipe,
        virtual_output=SpyOutput(),
        capture_factory=lambda _: cap,
        sleep_fn=lambda _: None,
        on_frame=lambda _f, m: published_states.append(m["state"]),
        on_enrollment_frame=lambda img, hint: guides.append((img, hint)),
    )
    # Deliberately keep safe_mode_active = True (no UI cover_button clicked)
    assert session.safe_mode_active is True
    session.begin_enrollment()
    session.request_pose_enrollment(1)  # Target pose = 1 (left), but detected pose = 0 (frontal)
    session.run()

    assert "protected" not in published_states, f"Session leaked live state during enrollment: {published_states}"
    assert True not in sent_frames, "Virtual output received unmasked live frame during enrollment"
    assert guides, "Expected enrollment guide frame"
    guide_img = guides[0][0]
    # Because detected_pose (0) != target_pose (1), rectangle color must be amber (140, 185, 220), not green (152, 198, 140)
    has_green = bool(np.any(np.all(guide_img == np.array([152, 198, 140], dtype=np.uint8), axis=-1)))
    has_amber = bool(np.any(np.all(guide_img == np.array([140, 185, 220], dtype=np.uint8), axis=-1)))
    assert has_amber and not has_green


def test_selecting_camera_placeholder_resets_cover_and_flip_syncs_saved_zone(tmp_path, qt_app, monkeypatch):
    import privacy_shield.desktop.main_window as mw_mod
    from PySide6.QtMultimedia import QMediaDevices

    class FakeWorker:
        def __init__(self, _pipeline, device, *_a, **_kw):
            self.running = True
            self.source = None
            self.device_index = device
            self.output_status = ("stopped", "")
            self.frame_ready = SimpleNamespace(connect=lambda *_: None)
            self.camera_error = SimpleNamespace(connect=lambda *_: None)
            self.finished = SimpleNamespace(connect=lambda *_: None)

        def update_config(self, **_kw):
            pass

        def start(self):
            pass

        def stop(self):
            self.running = False

        def wait(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr(mw_mod, "CameraWorker", FakeWorker)
    monkeypatch.setattr(
        mw_mod,
        "QtCameraSource",
        lambda *_a, **_kw: SimpleNamespace(
            camera=SimpleNamespace(errorOccurred=SimpleNamespace(connect=lambda *_: None)),
            start=lambda: None,
            stop=lambda: None,
            deleteLater=lambda: None,
        ),
    )
    devices = [
        SimpleNamespace(id=lambda: b"usb#cam1", description=lambda: "Webcam USB"),
    ]
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: devices)

    calls = []
    stub_worker = SimpleNamespace(
        begin_enrollment=lambda: calls.append("begin"),
        request_pose_enrollment=lambda _idx: None,
        finish_enrollment=lambda *, save: calls.append(("finish", save)) or True,
    )
    dlg = FaceEnrollmentDialog(stub_worker)
    dlg.close()  # Unshown dialog close must still clean up enrollment state
    assert calls == ["begin", ("finish", False)]

    window = _make_window(tmp_path, auto_start=False)
    try:
        window._set_zone((0.1, 0.2, 0.4, 0.6))
        assert window.video_label._saved_zone == pytest.approx((0.1, 0.2, 0.4, 0.6))
        window.flip_checkbox.setChecked(True)
        assert window.video_label._saved_zone == pytest.approx((0.6, 0.2, 0.9, 0.6))

        window.start_camera()
        active_worker = window.worker
        assert window.cover_button.isEnabled()
        window.cover_button.setChecked(True)

        # User selects 'Chọn camera' (index 0) while camera is running
        window.camera_combo.setCurrentIndex(0)
        window.sender = lambda: active_worker
        window._on_worker_finished()
        assert window.worker is None
        assert not window.cover_button.isChecked()
        assert not window.cover_button.isEnabled()
    finally:
        window.worker = None
        window.close()
        qt_app.processEvents()


def test_face_mode_persists_semantically_and_fails_closed_without_verification(tmp_path, qt_app):
    from PySide6.QtCore import QSettings

    ini_path = str(tmp_path / "face_mode_test.ini")

    # 1. User saves 'Chỉ hiện người đã đăng ký' ((False, True), canonical index 1) when verification_enabled=True
    settings1 = QSettings(ini_path, QSettings.Format.IniFormat)
    cfg1 = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    cfg1.set("face_recognition.template_path", str(tmp_path / "face.npy"))
    win1 = MainWindow(cfg1, _StubPipeline(cfg1), auto_start=False, settings=settings1)
    try:
        idx_only_owner = win1._find_face_policy_index((False, True))
        assert idx_only_owner >= 0
        win1.face_combo.setCurrentIndex(idx_only_owner)
        win1._save_settings()
    finally:
        win1.close()
        qt_app.processEvents()

    # 2. Re-open with verification_enabled=False (2-item combo): must FAIL-CLOSED to (True, True), NEVER (False, False) or None!
    settings2 = QSettings(ini_path, QSettings.Format.IniFormat)
    cfg2 = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    cfg2.set("face_recognition.verification_enabled", False)
    cfg2.set("face_recognition.template_path", str(tmp_path / "face.npy"))
    stub2 = _StubPipeline(cfg2)
    stub2.face_recognizer.verification_enabled = False
    win2 = MainWindow(cfg2, stub2, auto_start=False, settings=settings2)
    try:
        assert win2.face_combo.count() == 2
        assert win2._face_policy() == (True, True)
    finally:
        win2.close()
        qt_app.processEvents()


def test_camera_session_finish_enrollment_stays_covered_if_save_fails():
    cfg = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    save_ok = False

    class StubRecognizer:
        registered_embeddings = []

        def begin_enrollment(self):
            pass

        def finish_enrollment(self, *, save):
            return save_ok if save else True

    pipeline = SimpleNamespace(
        config=cfg,
        face_recognizer=StubRecognizer(),
        reset_tracking=lambda: None,
        privacy_screen=lambda _f, _r, fallback_size=(480, 640): np.zeros((*fallback_size, 3), dtype=np.uint8),
    )
    session = CameraSession(pipeline, virtual_output=SimpleNamespace(open=lambda: None, send_bgr=lambda _: None, close=lambda: None))
    session.begin_enrollment()
    assert session._enrolling is True

    # Failed save=True must NOT exit enrollment cover!
    assert session.finish_enrollment(save=True) is False
    assert session._enrolling is True

    # Cancel (save=False) cleanly exits enrollment
    assert session.finish_enrollment(save=False) is True
    assert session._enrolling is False


def test_start_camera_syncs_selected_preset_and_dialog_completion_styles_final_step(tmp_path, qt_app, monkeypatch):
    import privacy_shield.desktop.main_window as mw_mod

    received_configs = []

    class FakeWorker:
        def __init__(self, *_a, **_kw):
            self.running = True
            self.source = None
            self.device_index = -1
            self.output_status = ("stopped", "")
            self.frame_ready = SimpleNamespace(connect=lambda *_: None)
            self.camera_error = SimpleNamespace(connect=lambda *_: None)
            self.finished = SimpleNamespace(connect=lambda *_: None)

        def update_config(self, **kw):
            received_configs.append(kw)

        def start(self):
            pass

        def stop(self):
            self.running = False

        def wait(self):
            pass

        def deleteLater(self):
            pass

    monkeypatch.setattr(mw_mod, "CameraWorker", FakeWorker)
    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        window.preset_combo.setCurrentIndex(2)  # High / Rộng
        window.start_camera()
        assert received_configs
        last_cfg = received_configs[-1]
        assert last_cfg.get("default_mask_mode") == "solid_mask"
        assert last_cfg.get("expand_ratio") == pytest.approx(0.25)
        assert last_cfg.get("hold_frames") == 8
    finally:
        window.worker = None
        window.close()
        qt_app.processEvents()

    saved_calls = []
    worker = SimpleNamespace(
        begin_enrollment=lambda: None,
        request_pose_enrollment=lambda _idx: None,
        finish_enrollment=lambda *, save: saved_calls.append(save) or True,
    )
    dlg = FaceEnrollmentDialog(worker)
    try:
        dlg.current_step = 2
        dlg.on_enroll_result(True, "Đã lấy mẫu")
        assert "#244736" in dlg.step_widgets[2][0].styleSheet()
        dlg.capture_btn.click()
        assert saved_calls == [True]
    finally:
        dlg.close()


def test_studio_theme_rounds_all_controls_and_aligns_columns_on_laptop_screen(tmp_path, qt_app):
    from PySide6.QtWidgets import QFrame, QScrollArea, QTabWidget

    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        style = window.styleSheet()
        for selector in (
            "QTabBar::tab",
            "QComboBox::drop-down",
            "QCheckBox::indicator",
            "QSlider::groove:horizontal",
            "QSlider::handle:horizontal",
        ):
            assert selector in style, f"Missing rounded studio rule for {selector}"

        window.resize(1366, 768)
        window.show()
        qt_app.processEvents()

        monitor = window.findChild(QFrame, "monitor")
        panels = [f for f in window.findChildren(QFrame, "panel") if f.isVisible()]
        assert monitor is not None and panels
        monitor_top = monitor.mapTo(window, monitor.rect().topLeft()).y()
        output_top = panels[0].mapTo(window, panels[0].rect().topLeft()).y()
        assert abs(monitor_top - output_top) <= 4, (
            f"Left monitor ({monitor_top}) and right panel ({output_top}) must align horizontally"
        )

        tabs = window.findChild(QTabWidget)
        tabs.setCurrentIndex(0)
        qt_app.processEvents()
        rules_scroll = tabs.currentWidget()
        assert isinstance(rules_scroll, QScrollArea)
        assert rules_scroll.verticalScrollBar().maximum() == 0, (
            "All controls in Rules tab should fit cleanly on a 1366x768 laptop screen without clipping"
        )
    finally:
        window.close()
        qt_app.processEvents()


def test_confidence_slider_drag_does_not_strobe_preview_or_jump_diagnostics_layout(tmp_path, qt_app):
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QTabWidget

    updates = []
    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        window.resize(1280, 760)
        window.show()
        tabs = window.findChild(QTabWidget)
        tabs.setCurrentIndex(1)
        window.metrics_label.setText(
            "26.4 FPS xử lý\n31.2 ms xử lý mỗi khung\n34.0 ms từ nhận khung đến xử lý xong\nĐang che: Khuôn mặt"
        )
        qt_app.processEvents()
        y_with_4_lines = window.conf_slider.y()

        window._update_status_banner("starting")
        qt_app.processEvents()
        y_while_waiting = window.conf_slider.y()
        assert y_with_4_lines == y_while_waiting, (
            f"Diagnostics controls jumped vertically ({y_with_4_lines} -> {y_while_waiting}) when metrics reset"
        )

        fake_worker = SimpleNamespace(
            running=True,
            device_index=-1,
            output_status=("sending", ""),
            update_config=lambda **kw: updates.append(kw),
        )
        window.worker = fake_worker
        live_img = QImage(320, 180, QImage.Format.Format_RGB888)
        live_img.fill(0x334455)
        window.video_label.set_frame(live_img)
        window.status_banner.setText("Đang xử lý")

        # Simulate interactive mouse drag across multiple slider values
        window.conf_slider.setSliderDown(True)
        for val in (30, 42, 58):
            window.conf_slider.setValue(val)
        assert "0.58" in window.conf_val_label.text()
        assert updates == [], f"Slider drag must not spam worker resets on intermediate ticks: {updates}"
        assert not window.video_label._image.isNull(), "Preview must not flash black during slider drag"

        # Releasing the slider commits the final threshold exactly once
        window.conf_slider.setSliderDown(False)
        window.conf_slider.sliderReleased.emit()
        assert len(updates) == 1 and updates[0]["confidence"] == pytest.approx(0.58)
    finally:
        window.worker = None
        window.close()
        qt_app.processEvents()


def test_noisy_dim_room_qr_scan_stays_fast_without_false_recovery():
    import time

    from privacy_shield.inference.qr_regions import find_qr_regions

    rng = np.random.default_rng(42)
    room = np.full((720, 1280, 3), 34, dtype=np.int16)
    for idx, left in enumerate((110, 340, 570, 800)):
        room[140:500, left : left + 190] = 148 - idx * 6
    # High-ISO dim webcam grain (>10 single-step diff, but low global contrast compared to QR modules)
    noisy = np.clip(room + rng.integers(-11, 12, size=room.shape, dtype=np.int16), 0, 255).astype(np.uint8)

    find_qr_regions(noisy)  # Warmup
    timings = []
    for _ in range(5):
        t0 = time.perf_counter()
        assert find_qr_regions(noisy) == []
        timings.append((time.perf_counter() - t0) * 1000)
    assert float(np.median(timings)) < 12.0, f"Noisy non-QR room took {np.median(timings):.2f} ms"


def test_seven_product_ux_polish_invariants(tmp_path, qt_app):
    from PySide6.QtWidgets import QDialogButtonBox, QLabel, QScrollArea, QTabWidget

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipe = _StubPipeline(config)
    pipe.detector.manifest = SimpleNamespace(
        status="validated",
        source="Local fine-tuning on a provenance-audited YOLO dataset (dynamic ONNX export)",
    )
    window = _make_window(tmp_path, pipeline=pipe, auto_start=False, demo=True)
    try:
        window.resize(1180, 760)
        window.show()
        qt_app.processEvents()
        assert window.status_bar.currentMessage() == ""

        # 1 & 4. Tab renamed to "Tùy chỉnh", no English manifest dump, zero vertical scrollbar at 1180x760
        tabs = window.findChild(QTabWidget)
        assert tabs is not None
        assert tabs.tabText(1) == "Tùy chỉnh"
        tabs.setCurrentIndex(1)
        qt_app.processEvents()
        all_labels = [lbl.text() for lbl in window.findChildren(QLabel)]
        assert "Hiệu năng trực tiếp" in all_labels
        assert "Model đã đánh giá" not in all_labels
        assert not any("provenance-audited" in txt for txt in all_labels)
        tuning_scroll = tabs.currentWidget()
        assert isinstance(tuning_scroll, QScrollArea)
        assert tuning_scroll.verticalScrollBar().maximum() == 0

        # 2. Unimplemented experimental placeholder "smartphone_screen" is hidden
        assert "smartphone_screen" not in window.class_checkboxes

        # 3. "Xóa mẫu" button is disabled when no face template exists, enabled once enrolled
        assert not window.remove_face_button.isEnabled()
        pipe.face_recognizer.registered_embeddings = [np.ones(512, dtype=np.float32)]
        window.update_face_status_label()
        assert window.remove_face_button.isEnabled()

        # 5. "Vẽ vùng che" toggles dynamically to "Hủy vẽ" when active
        assert window.draw_button.text() == "Vẽ vùng che"
        window.draw_button.setChecked(True)
        assert window.draw_button.text() == "Hủy vẽ"
        window.draw_button.setChecked(False)
        assert window.draw_button.text() == "Vẽ vùng che"

        # 6 & 7. SpinBox arrows, primary CTA styling on dialogs, transparent disabled checkbox, and zone status feedback
        style = window.styleSheet()
        assert "QSpinBox::up-arrow" in style and "QSpinBox::down-arrow" in style
        assert "QPushButton#primary_action" in style
        assert "QCheckBox:disabled" in style and "background: transparent" in style
        zdlg = window._create_zone_dialog()
        try:
            bbox = zdlg.findChild(QDialogButtonBox)
            assert bbox is not None
            save_btn = bbox.button(QDialogButtonBox.StandardButton.Save)
            assert save_btn.objectName() == "primary_action"
        finally:
            zdlg.close()

        window._set_zone((0.2, 0.2, 0.8, 0.8))
        assert window.status_bar.currentMessage() == "Đã lưu vùng che cố định"
        window._set_zone(None)
        assert window.status_bar.currentMessage() == "Đã xóa vùng che cố định"
    finally:
        window.close()
        qt_app.processEvents()


def test_application_brand_icon_assets_and_window_wiring(tmp_path, qt_app):
    from PIL import IcoImagePlugin
    from privacy_shield.desktop.app_icon import (
        app_icon_ico_path,
        app_icon_svg_path,
        configure_windows_app_id,
        load_app_icon,
    )
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QLabel

    svg_path = app_icon_svg_path()
    ico_path = app_icon_ico_path()
    assert svg_path.is_file()
    assert ico_path.is_file()
    with ico_path.open("rb") as stream:
        ico = IcoImagePlugin.IcoFile(stream)
        required = {(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)}
        assert required.issubset(set(ico.sizes()))

    configure_windows_app_id()
    icon = load_app_icon()
    assert not icon.isNull()
    for px in (16, 24, 48, 256):
        assert not icon.pixmap(QSize(px, px)).isNull()

    window = _make_window(tmp_path, auto_start=False, demo=True)
    try:
        assert not window.windowIcon().isNull()
        brand_lbl = window.findChild(QLabel, "brand_mark")
        assert brand_lbl is not None
        assert not brand_lbl.pixmap().isNull()
    finally:
        window.close()
        qt_app.processEvents()




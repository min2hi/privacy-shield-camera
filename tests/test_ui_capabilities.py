from __future__ import annotations

import time
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

PySide6 = pytest.importorskip("PySide6")

MainWindow = import_module("privacy_shield.desktop.main_window").MainWindow
config_module = import_module("privacy_shield.storage.config")
APP_ROOT = config_module.APP_ROOT
ConfigLoader = config_module.ConfigLoader


class FakePipeline:
    def __init__(self, config):
        self.config = config
        self.detector = type(
            "DetectorFixture",
            (),
            {"confidence": 0.25, "supported_class_names": {"cell phone"}},
        )()
        self.face_recognizer = type("FaceFixture", (), {"registered_embeddings": []})()
        self.masker = type("MaskFixture", (), {"override_mask_mode": None})()
        self.mask_owner_face = True
        self.mask_strangers_face = False


def test_unsupported_model_classes_are_disabled_in_ui(tmp_path, qt_app):
    from PySide6.QtCore import QSettings

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    window = MainWindow(
        config=config,
        pipeline=FakePipeline(config),
        auto_start=False,
        settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
    )
    try:
        assert window.class_checkboxes["cell phone"].isEnabled()
        assert window.class_checkboxes["cell phone"].isChecked()
        assert not window.class_checkboxes["id_card"].isEnabled()
        assert not window.class_checkboxes["id_card"].isChecked()
        assert window.selected_classes == ["cell phone"]
    finally:
        window.close()
        qt_app.processEvents()


def test_yunet_package_only_offers_face_masking_controls(tmp_path, qt_app):
    from PySide6.QtCore import QSettings

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipeline = FakePipeline(config)
    pipeline.face_recognizer.verification_enabled = False
    window = MainWindow(
        config, pipeline, auto_start=False,
        settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
    )
    try:
        assert window.face_combo.count() == 2
        assert window._face_policy() == (True, True)
        assert window.enroll_button.isHidden()
        window.face_combo.setCurrentIndex(1)
        assert window._face_policy() == (False, False)
    finally:
        window.close()
        qt_app.processEvents()


class MockPipelineForFeatures:
    def __init__(self, config):
        self.config = config
        self.detector = type(
            "DetectorFixture",
            (),
            {"confidence": 0.25, "supported_class_names": {"cell phone"}},
        )()
        self.face_recognizer = type("FaceFixture", (), {"registered_embeddings": []})()
        self.masker = type(
            "MaskFixture",
            (),
            {"override_mask_mode": None, "default_mask_mode": "mosaic", "expand_ratio": 0.15},
        )()
        self.smoothing = type("SmoothFixture", (), {"hold_frames": 5})()
        self.reset_tracking_called = False
        self.mask_owner_face = True
        self.mask_strangers_face = False

    def reset_tracking(self):
        self.reset_tracking_called = True


def test_status_banner_and_presets_and_settings(tmp_path, qt_app):
    from PySide6.QtCore import QSettings

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipeline = MockPipelineForFeatures(config)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(
        config=config,
        pipeline=pipeline,
        auto_start=False,
        settings=settings,
    )
    try:
        # 1. Test Status Banner initial state & updates
        assert window.status_banner.text() == "Camera đang tắt"
        
        window._update_status_banner("paused_safe")
        assert window.status_banner.text() == "Màn hình che đang bật"
        
        window._update_status_banner("error")
        assert window.status_banner.text() == "Nguồn hình gặp lỗi"
        
        window._update_status_banner("starting")
        assert window.status_banner.text() == "Đang chuẩn bị hình ảnh"
        
        # Test toggling safe mode updates banner
        window.on_protection_toggled(False)
        assert window.status_banner.text() == "Màn hình che đang bật"
        
        window.on_protection_toggled(True)
        assert window.status_banner.text() == "Camera đang tắt"
        
        # Test camera error updates banner
        window.on_camera_error("Test error")
        assert window.status_banner.text() == "Nguồn hình gặp lỗi"

        # 2. Test Privacy Presets selector
        assert window.preset_combo.count() == 3
        # Switch to Low preset (index 0)
        window.preset_combo.setCurrentIndex(0)
        assert pipeline.masker.default_mask_mode == "gaussian_blur"
        assert pipeline.masker.expand_ratio == 0.05
        assert pipeline.smoothing.hold_frames == 2
        assert pipeline.reset_tracking_called is True

        # Switch to High preset (index 2)
        pipeline.reset_tracking_called = False
        window.preset_combo.setCurrentIndex(2)
        assert pipeline.masker.default_mask_mode == "solid_mask"
        assert not window.mask_mode_combo.isEnabled()
        assert window._mask_override() == "solid_mask"
        assert pipeline.masker.expand_ratio == 0.25
        assert pipeline.smoothing.hold_frames == 8
        assert pipeline.reset_tracking_called is True

        # 3. Test Settings Persistence
        window.conf_slider.setValue(42)
        window.mask_mode_combo.setCurrentIndex(2)
        window.preset_combo.setCurrentIndex(0)
        assert window.mask_mode_combo.isEnabled()
        assert window._mask_override() == "gaussian_blur"
        window._save_settings()

        assert int(settings.value("confidence")) == 42
        assert int(settings.value("mask_mode_index")) == 2
        assert int(settings.value("preset_index")) == 0

        # Change values and reload
        window.conf_slider.setValue(80)
        window.mask_mode_combo.setCurrentIndex(1)
        window.preset_combo.setCurrentIndex(2)
        window._load_settings()

        assert window.conf_slider.value() == 42
        assert window.mask_mode_combo.currentIndex() == 2
        assert window.preset_combo.currentIndex() == 0
    finally:
        window.close()
        qt_app.processEvents()


def test_virtual_camera_ui_controls(tmp_path, qt_app):
    from PySide6.QtCore import QSettings

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipeline = MockPipelineForFeatures(config)
    window = MainWindow(
        config=config,
        pipeline=pipeline,
        auto_start=False,
        settings=QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat),
    )
    try:
        assert hasattr(window, "vcam_switch")
        assert hasattr(window, "vcam_status_lbl")
        assert window.vcam_switch.isChecked() == config.get("output.virtual_camera.enabled", False)
        assert window.vcam_status_lbl.text() == "Chưa phát"
        window._render_output("opening")
        assert window.vcam_status_lbl.text() == "Đang mở camera ảo"
        window._render_output("sending")
        assert window.vcam_status_lbl.text() == "Đang gửi hình đã xử lý"
        window._render_output("error", "Không có backend")
        assert window.vcam_status_lbl.text() == "Camera ảo gặp lỗi"
        assert window.output_detail.text() == "Không có backend"
        assert not window.vcam_switch.isChecked()
    finally:
        window.close()
        qt_app.processEvents()


def test_camera_zone_stays_with_device_after_reordering_and_removal(tmp_path, qt_app, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtMultimedia import QMediaDevices

    class Device:
        def __init__(self, identifier):
            self.identifier = identifier

        def id(self):
            return self.identifier.encode()

        def description(self):
            return self.identifier

    first, second = Device("Integrated Camera"), Device("USB Camera")
    detected = [first, second]
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: detected)
    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("zones/0", "[0.2, 0.2, 0.5, 0.5]")
    window = MainWindow(config, MockPipelineForFeatures(config), auto_start=False, settings=settings)
    try:
        assert window.camera_combo.currentText() == first.description()
        assert window.zone is None
        assert "đặt lại vùng che" in window.zone_status.text()
        zone = (0.1, 0.2, 0.5, 0.6)
        window._set_zone(zone)
        detected.reverse()
        window._refresh_cameras()
        assert window.camera_combo.currentText() == first.description()
        assert window.zone == zone
        window._source_rotation = 90
        assert window.zone == pytest.approx((0.4, 0.1, 0.8, 0.5))
        window._set_zone((0.25, 0.125, 0.75, 0.5))
        assert window.preferences.load_zone(window.camera_combo.currentData()) == (0.125, 0.25, 0.5, 0.75)
        window.flip_checkbox.setChecked(True)
        assert window.preferences.load_horizontal_flip(window.camera_combo.currentData())
        window._set_zone((0.125, 0.25, 0.375, 0.5))
        assert window.preferences.load_zone(window.camera_combo.currentData()) == (0.25, 0.125, 0.5, 0.375)
        assert window.zone == (0.125, 0.25, 0.375, 0.5)
        window.camera_combo.setCurrentIndex(window.camera_combo.findText(second.description()))
        assert not window.flip_checkbox.isChecked()
        assert window.zone is None
        window.camera_combo.setCurrentIndex(window.camera_combo.findText(first.description()))
        assert window.flip_checkbox.isChecked()
        window.camera_combo.setCurrentIndex(window.camera_combo.findText(second.description()))
        detected.remove(second)
        window._refresh_cameras()
        assert window.camera_combo.currentData() is None
        assert window.zone is None
    finally:
        window.close()
        qt_app.processEvents()


def test_known_mirrored_webcam_is_corrected_without_a_saved_setting(tmp_path, qt_app, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtMultimedia import QMediaDevices

    cameras = [
        SimpleNamespace(id=lambda: b"usb#VID_13D3&PID_54B6&MI_00#fixture", description=lambda: "Integrated Camera"),
        SimpleNamespace(id=lambda: b"usb#VID_13D3&PID_54B7&MI_00#fixture", description=lambda: "Integrated Camera"),
    ]
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: cameras)
    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    settings = QSettings(str(tmp_path / "clean.ini"), QSettings.Format.IniFormat)
    window = MainWindow(config, MockPipelineForFeatures(config), auto_start=False, settings=settings)
    try:
        known_camera = window.camera_combo.currentIndex()
        assert window.flip_checkbox.isChecked()
        assert not any(key.startswith("camera/flip_horizontal/") for key in settings.allKeys())
        window.camera_combo.setCurrentIndex(known_camera + 1)
        assert not window.flip_checkbox.isChecked()
        window.camera_combo.setCurrentIndex(known_camera)
        assert window.flip_checkbox.isChecked()
        window.flip_checkbox.setChecked(False)
        window.camera_combo.setCurrentIndex(known_camera + 1)
        window.camera_combo.setCurrentIndex(known_camera)
        assert not window.flip_checkbox.isChecked()
    finally:
        window.close()
        qt_app.processEvents()


def test_camera_inbox_uses_latest_frame_and_releases_waiting_reader(qt_app):
    from privacy_shield.desktop.camera_source import VideoInbox
    from PySide6.QtCore import QSize
    from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat

    inbox = VideoInbox()
    fmt = QVideoFrameFormat(QSize(2, 2), QVideoFrameFormat.PixelFormat.Format_BGRA8888)
    for red in (5, 79):
        video = QVideoFrame(fmt)
        assert video.map(QVideoFrame.MapMode.WriteOnly)
        video.bits(0)[:] = bytes([21, 42, red, 255]) * (video.mappedBytes(0) // 4)
        video.unmap()
        inbox.receive(video)
    ok, pixels = inbox.read()
    assert ok and pixels.shape == (2, 2, 3)
    assert pixels[0, 0].tolist() == [21, 42, 79]
    assert inbox.captured_at is not None
    inbox.release()
    assert inbox.read() == (False, None)


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_camera_inbox_rotates_upright_without_selfie_mirroring(qt_app, degrees):
    from privacy_shield.desktop.camera_source import VideoInbox
    from PySide6.QtCore import QSize
    from PySide6.QtMultimedia import QVideoFrame, QVideoFrameFormat

    video = QVideoFrame(QVideoFrameFormat(QSize(3, 2), QVideoFrameFormat.PixelFormat.Format_BGRA8888))
    assert video.map(QVideoFrame.MapMode.WriteOnly)
    grid = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    rows = np.frombuffer(video.bits(0), dtype=np.uint8).reshape(2, video.bytesPerLine(0))
    pixels = rows[:, :12].reshape(2, 3, 4)
    pixels[:, :, :3] = np.stack((grid + 1, grid + 2, grid), axis=2)
    pixels[:, :, 3] = 255
    video.unmap()
    rotation = type(video.rotation())(degrees) if hasattr(video, "rotation") else type(video.rotationAngle())(degrees)
    if hasattr(video, "setRotation"):
        video.setRotation(rotation)
    else:
        video.setRotationAngle(rotation)
    video.setMirrored(True)

    inbox = VideoInbox()
    inbox.receive(video)
    ok, frame = inbox.read()

    assert ok and inbox.rotation == degrees
    np.testing.assert_array_equal(frame[:, :, 2], np.rot90(grid, -(degrees // 90)))


def test_diagnostics_can_scroll_at_minimum_window_size(tmp_path, qt_app):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QScrollArea, QTabWidget

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(config, MockPipelineForFeatures(config), auto_start=False, settings=settings)
    try:
        window.resize(window.minimumSize())
        tabs = window.findChild(QTabWidget)
        tabs.setCurrentIndex(1)
        window.metrics_label.setText("29.4 FPS\n26 ms xử lý\n28 ms từ nhận khung đến xử lý xong")
        window.show()
        qt_app.processEvents()
        diagnostics = tabs.currentWidget()
        assert isinstance(diagnostics, QScrollArea)
        assert diagnostics.verticalScrollBar().maximum() > 0
        diagnostics.ensureWidgetVisible(window.conf_slider)
        assert diagnostics.viewport().rect().contains(window.conf_slider.mapTo(diagnostics.viewport(), window.conf_slider.rect().center()))
    finally:
        window.close()
        qt_app.processEvents()


def test_worker_keeps_only_latest_preview_and_owns_the_bgr_pixels(qt_app):
    from privacy_shield.desktop.camera_worker import CameraWorker
    from PySide6.QtTest import QSignalSpy

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipeline = MockPipelineForFeatures(config)
    pipeline.privacy_screen = lambda frame, _: np.zeros_like(frame)
    worker = CameraWorker(pipeline, -1, [])
    trace = QSignalSpy(worker.frame_ready)
    frame = np.zeros((4, 5, 3), dtype=np.uint8)
    for sequence in range(10):
        frame[:] = [5, 10, sequence]
        worker._emit_frame(frame, {"state": "protected", "sequence": sequence})
    frame.fill(0)
    assert trace.count() == 1
    image, metrics = worker.take_frame()
    assert metrics["sequence"] == 9
    assert image.pixelColor(0, 0).getRgb() == (9, 10, 5, 255)
    assert worker.take_frame() is None
    worker._emit_frame(frame, {"state": "paused_safe"})
    assert trace.count() == 2
    assert worker.take_frame()[0].isNull()


def test_preview_expires_while_camera_is_silent_and_rejects_late_frames(tmp_path, qt_app, monkeypatch):
    from privacy_shield.desktop.camera_worker import CameraWorker
    from PySide6.QtCore import QSettings

    desktop = import_module("privacy_shield.desktop.main_window")
    now = time.perf_counter()
    times = SimpleNamespace(perf_counter=lambda: now)
    monkeypatch.setattr(desktop, "time", times)
    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    pipeline = MockPipelineForFeatures(config)
    pipeline.privacy_screen = lambda frame, _: np.zeros_like(frame)
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(config, pipeline, auto_start=False, settings=settings)
    worker = CameraWorker(pipeline, -1, [])
    window.worker = worker
    worker.frame_ready.connect(window.on_frame_ready)
    image = np.full((4, 5, 3), 180, dtype=np.uint8)
    metrics = {"state": "protected", "policy_revision": 0, "preview_deadline": now + 0.3}
    try:
        worker._emit_frame(image, metrics)
        assert window.last_frame_state == "protected"
        assert not window.video_label._image.isNull()
        now += 0.4
        window._expire_preview()
        assert window.video_label._image.isNull()
        assert not window.draw_button.isEnabled()
        worker._emit_frame(image, metrics)
        assert window.video_label._image.isNull()
        worker._emit_frame(image, {**metrics, "preview_deadline": now + 0.3})
        assert not window.video_label._image.isNull()
        window.on_confidence_changed(30)
        assert window.video_label._image.isNull()
        assert window.status_banner.text() == "Đang chuẩn bị hình ảnh"
    finally:
        worker.stop()
        window.worker = None
        window.close()
        qt_app.processEvents()

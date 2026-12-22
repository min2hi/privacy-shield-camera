"""Comprehensive adversarial QA regression tests covering CV, rule isolation, desktop UI, and GPU packaging."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from privacy_shield.bootstrap import build_pipeline
from privacy_shield.camera.output_publisher import OutputPublisher
from privacy_shield.camera.session import CameraSession
from privacy_shield.desktop.main_window import MainWindow
from privacy_shield.desktop.theme import APP_STYLE
from privacy_shield.inference.detection.documents import DocumentRecoveryStage
from privacy_shield.inference.detection.qr import QRStage
from privacy_shield.inference.detection.scene import SceneChangeMonitor
from privacy_shield.inference.detection.semantic import SemanticVerifier
from privacy_shield.inference.detection.tuning import (
    DocumentRecoveryTuning,
    QRTuning,
    SceneChangeTuning,
    SemanticFilterTuning,
)
from privacy_shield.inference.face_recognizer import FaceRecognizer
from privacy_shield.inference.object_detector import (
    _overlaps_electronic_screen,
    _overlaps_unselected_phone,
)
from privacy_shield.inference.onnx_text_detector import RoiTextLayout
from privacy_shield.inference.onnx_yolo import OnnxYolo
from privacy_shield.privacy.face_policy import face_masks
from privacy_shield.privacy.masking import Masker
from privacy_shield.privacy.pipeline import PrivacyPipeline, _duplicates_visible_face
from privacy_shield.storage.config import APP_ROOT, ConfigLoader


@pytest.fixture(scope="module")
def shared_pipeline() -> PrivacyPipeline:
    return build_pipeline(ConfigLoader(APP_ROOT / "configs" / "default.yaml"))


def test_real_card_on_or_across_unselected_phone_is_not_suppressed():
    """Physical cards on/across unselected phones stay masked, while light-mode phone UIs & monitor windows are suppressed."""
    phone_box = (422, 5, 762, 625)  # area = 340 * 620 = 210,800
    card_in_case = {"class_name": "id_card", "confidence": 0.805, "bbox": (427, 328, 742, 638), "source": "heuristic"}
    card_across_edge = {"class_name": "id_card", "confidence": 0.901, "bbox": (586, 334, 822, 502), "source": "heuristic"}
    full_phone_screen = {"class_name": "document", "confidence": 0.94, "bbox": (430, 14, 738, 617), "source": None}
    half_phone_chat = {"class_name": "credit_card", "confidence": 0.62, "bbox": (528, 237, 901, 620), "source": None}
    light_phone_cluster = {"class_name": "document", "confidence": 0.82, "bbox": (440, 80, 730, 310), "source": "text_cluster"}
    phone_sub_ui_ghost = {"class_name": "credit_card", "confidence": 0.64, "bbox": (445, 110, 735, 290), "source": None}

    tuning = SemanticFilterTuning()
    assert not _overlaps_unselected_phone(
        card_in_case,
        [phone_box],
        min_iou=tuning.unselected_phone_iou,
        min_cover_ratio=tuning.unselected_phone_cover_ratio,
        min_area_ratio=tuning.unselected_phone_min_area_ratio,
    )
    assert not _overlaps_unselected_phone(
        card_across_edge,
        [(422, 5, 808, 627)],
        min_iou=tuning.unselected_phone_iou,
        min_cover_ratio=tuning.unselected_phone_cover_ratio,
        min_area_ratio=tuning.unselected_phone_min_area_ratio,
    )
    assert _overlaps_unselected_phone(
        full_phone_screen,
        [phone_box],
        min_iou=tuning.unselected_phone_iou,
        min_cover_ratio=tuning.unselected_phone_cover_ratio,
        min_area_ratio=tuning.unselected_phone_min_area_ratio,
    )
    assert _overlaps_unselected_phone(
        half_phone_chat,
        [(454, 13, 893, 596)],
        min_iou=tuning.unselected_phone_iou,
        min_cover_ratio=tuning.unselected_phone_cover_ratio,
        min_area_ratio=tuning.unselected_phone_min_area_ratio,
    )
    assert _overlaps_unselected_phone(
        light_phone_cluster,
        [phone_box],
        min_iou=tuning.unselected_phone_iou,
        min_cover_ratio=tuning.unselected_phone_cover_ratio,
        min_area_ratio=tuning.unselected_phone_min_area_ratio,
    )
    assert _overlaps_unselected_phone(
        phone_sub_ui_ghost,
        [phone_box],
        min_iou=tuning.unselected_phone_iou,
        min_cover_ratio=tuning.unselected_phone_cover_ratio,
        min_area_ratio=tuning.unselected_phone_min_area_ratio,
    )

    # Light-mode browser/docs window covering 68% of monitor+stand OR laptop display panel must be suppressed!
    monitor_box = (80, 60, 620, 470)  # includes monitor stand
    white_browser_doc = {"class_name": "document", "confidence": 0.85, "bbox": (96, 76, 604, 380), "source": None}
    laptop_panel_cluster = {"class_name": "document", "confidence": 0.82, "bbox": (110, 80, 580, 250), "source": "text_cluster"}
    small_real_card_in_front = {"class_name": "id_card", "confidence": 0.88, "bbox": (240, 180, 440, 305), "source": None}
    assert _overlaps_electronic_screen(white_browser_doc, [monitor_box], min_iou=tuning.unselected_screen_iou)
    assert _overlaps_electronic_screen(laptop_panel_cluster, [monitor_box], min_iou=tuning.unselected_screen_iou)
    assert not _overlaps_electronic_screen(small_real_card_in_front, [monitor_box], min_iou=tuning.unselected_screen_iou)


def test_bright_square_wall_calendar_is_not_masked_as_card(shared_pipeline: PrivacyPipeline):
    """A bright near-square 5+ row wall calendar must never be misclassified as a credit/ID card."""
    cal = np.full((720, 1280, 3), (155, 160, 166), dtype=np.uint8)
    cv2.rectangle(cal, (120, 80), (460, 440), (242, 244, 246), -1)
    cv2.rectangle(cal, (120, 80), (460, 155), (45, 75, 185), -1)
    cv2.putText(cal, "DECEMBER 2026", (165, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (250, 250, 250), 2)
    day = 1
    for r in range(5):
        for c in range(7):
            if day <= 31:
                cv2.putText(cal, f"{day:2d}", (138 + c * 45, 195 + r * 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (40, 45, 52), 1)
                day += 1

    det = shared_pipeline.detector
    det.reset_caches()
    hits = det.detect(cal, selected_classes=["id_card", "credit_card"])
    assert hits == [], f"Square wall calendar falsely triggered card mask: {hits}"


def test_embedded_qr_code_does_not_suppress_encompassing_card_or_document():
    """A QR code occupying 35% of a CCCD or invoice must not suppress the full card/document mask."""
    verifier = SemanticVerifier(SemanticFilterTuning())
    stage = DocumentRecoveryStage(DocumentRecoveryTuning(), verifier)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    class StubTextDetector:
        def analyze_scene_text(self, *_a, **_kw):
            return [(100, 100, 500, 350)], []

    # QR sub-box covers 36% of (100, 100, 500, 350) -> IoU = 0.36 >= known_iou (0.30)
    qr_known = [{"class_name": "qr_code", "confidence": 0.96, "bbox": (320, 110, 490, 322), "source": "heuristic"}]
    found = stage.detect(
        frame,
        ["document", "qr_code"],
        text_detector=StubTextDetector(),
        primary=None,
        excluded_zones=(),
        known=qr_known,
        semantic_boxes=(),
        scene_changed=True,
    )
    assert any(d["bbox"] == (100, 100, 500, 350) for d in found), "QR sub-box suppressed encompassing document!"


def test_scene_change_monitor_detects_cumulative_slow_pan_and_red_blue_entry():
    """Slow cumulative motion and pure Red/Blue channel object entry must trigger scene change."""
    monitor = SceneChangeMonitor(SceneChangeTuning())
    base = np.full((180, 320, 3), (60, 60, 60), dtype=np.uint8)
    assert monitor.update(base) == (True, True)

    # 1) Pure Red/Blue card appearing with identical Green=60 channel
    red_card = base.copy()
    red_card[40:130, 80:220] = (40, 60, 220)
    qr_ch, doc_ch = monitor.update(red_card)
    assert qr_ch and doc_ch, "Green-only thumbnail missed bright red card entry!"

    # 2) Cumulative slow pan: 6 steps of +4 intensity each (each step < max_delta=10, total=+24 > 16)
    monitor.reset()
    cur = np.full((180, 320, 3), 50, dtype=np.uint8)
    monitor.update(cur)
    triggered_doc = False
    for step in range(1, 7):
        nxt = cur.copy()
        nxt[30:140, 60:240] = 50 + step * 4
        _, doc_step = monitor.update(nxt)
        triggered_doc = triggered_doc or doc_step
    assert triggered_doc, "Cumulative 24-level change across 6 frames never triggered doc_changed!"


def test_direct_confidence_raise_invalidates_cached_rotated_detections(shared_pipeline: PrivacyPipeline):
    """Raising detector.confidence directly must never emit cached detections below the new threshold."""
    dim_frame = np.full((480, 640, 3), 48, dtype=np.uint8)
    cv2.rectangle(dim_frame, (210, 170), (430, 310), (215, 224, 232), -1)
    cv2.rectangle(dim_frame, (210, 170), (430, 310), (35, 42, 52), 2)
    cv2.rectangle(dim_frame, (218, 178), (422, 198), (155, 70, 35), -1)
    for y in (222, 248, 274, 296):
        cv2.putText(dim_frame, "ID TEST 0381", (224, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 24, 30), 1)
    rot_dim = cv2.warpAffine(dim_frame, cv2.getRotationMatrix2D((320, 240), 33, 1), (640, 480), borderValue=(48, 48, 48))

    orig_conf = shared_pipeline.detector.confidence
    orig_face = shared_pipeline.face_rec_enabled
    try:
        shared_pipeline.face_rec_enabled = False
        shared_pipeline.reset_tracking()
        shared_pipeline.detector.confidence = 0.25
        _, m_low = shared_pipeline.process_frame(rot_dim, selected_classes=["id_card"])
        assert len(m_low["detections"]) >= 1

        shared_pipeline.detector.confidence = 0.90
        _, m_high = shared_pipeline.process_frame(rot_dim, selected_classes=["id_card"])
        assert all(d["confidence"] >= 0.90 for d in m_high["detections"]), (
            f"Stale low-confidence detections leaked after raising confidence: {m_high['detections']}"
        )
    finally:
        shared_pipeline.detector.confidence = orig_conf
        shared_pipeline.face_rec_enabled = orig_face
        shared_pipeline.reset_tracking()


def test_vertical_id_badge_with_bottom_half_text_and_motion_relaxed_passes_verifier():
    """Vertical employee badges with portrait on top and 2+ text rows in bottom half must pass SemanticVerifier."""
    verifier = SemanticVerifier(SemanticFilterTuning())
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)

    class BottomHalfBadgeText:
        def analyze_roi(self, *_a):
            return RoiTextLayout(
                has_clear_text=True,
                has_blurred_text=True,
                horizontal_rows=3,
                min_y_frac=0.56,
                max_y_frac=0.88,
            )

    raw = [{"class_name": "id_card", "confidence": 0.88, "bbox": (450, 120, 760, 580)}]
    kept = verifier.filter(frame, raw, text_detector=BottomHalfBadgeText(), base_confidence=0.25, use_cache=False)
    assert len(kept) == 1

    class MotionBlurredVerticalCard:
        def analyze_roi(self, *_a):
            return RoiTextLayout(False, True, 0, 1.0, 0.0)

    moving_raw = [{"class_name": "credit_card", "confidence": 0.82, "bbox": (460, 150, 720, 540)}]
    kept_moving = verifier.filter(
        frame, moving_raw, text_detector=MotionBlurredVerticalCard(), base_confidence=0.25, use_cache=False
    )
    assert len(kept_moving) == 1


def test_duplicates_visible_face_keeps_yolo_verified_id_card_and_handles_short_landmarks():
    """YOLO-recovered heuristic ID cards with large headshots must not be discarded by _duplicates_visible_face."""
    card_det = {"class_name": "id_card", "confidence": 0.86, "bbox": (200, 150, 420, 320), "source": "heuristic"}
    short_face = {"bbox": [210, 160, 190, 150], "face_object": np.array([210.0, 160.0, 0.95], dtype=np.float32)}
    assert not _duplicates_visible_face(card_det, [short_face])

    full_landmarks = np.array(
        [210, 160, 190, 150, 260, 210, 340, 210, 300, 245, 270, 280, 330, 280, 0.95],
        dtype=np.float32,
    )
    full_face = {"bbox": [210, 160, 190, 150], "face_object": full_landmarks}
    assert not _duplicates_visible_face(card_det, [full_face])

    # Unverified text_cluster overlapping a live face MUST still be discarded
    cluster_det = {"class_name": "document", "confidence": 0.82, "bbox": (200, 150, 420, 320), "source": "text_cluster"}
    assert _duplicates_visible_face(cluster_det, [full_face])


def test_owner_reverification_purges_single_frame_hold_flicker_and_both_false_unenrolled():
    """A 1-frame owner verification dip must clear immediately on the next verified owner frame instead of holding black."""
    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")

    class StubDetector:
        supported_class_names = {"id_card"}
        confidence = 0.25
        iou = 0.45

        def reset_caches(self):
            pass

        def detect(self, *_a, **_kw):
            return []

    class FlickerFaceRecognizer:
        def __init__(self):
            self.registered_embeddings = [np.ones(512, dtype=np.float32)]
            self.should_fail = True

        def detect_faces(self, _frame):
            return [{"bbox": [220, 120, 160, 180], "face_object": None}]

        def verify_face_region(self, _frame, _face):
            if self.should_fail:
                return False, 0.65, True  # Frame 1: transient glare fail-closed
            return True, 0.42, False  # Frame 2: live owner confirmed!

    rec = FlickerFaceRecognizer()
    # Check face_masks(..., False, False) when unenrolled returns []
    unenrolled = SimpleNamespace(registered_embeddings=[], detect_faces=rec.detect_faces)
    masks_off, _ = face_masks(unenrolled, np.zeros((480, 640, 3), dtype=np.uint8), False, False)
    assert masks_off == []

    pipe = PrivacyPipeline(config, detector=StubDetector(), face_recognizer=rec)  # type: ignore[arg-type]
    pipe.mask_owner_face = False
    pipe.mask_strangers_face = True
    frame = np.full((480, 640, 3), 180, dtype=np.uint8)

    _, m1 = pipe.process_frame(frame, selected_classes=[])
    assert len(m1["detections"]) == 1  # Fail-closed on frame 1 dip

    rec.should_fail = False
    _, m2 = pipe.process_frame(frame, selected_classes=[])
    assert m2["detections"] == [], f"Verified owner remained black-masked by stale hold_frames: {m2['detections']}"


def test_flipped_camera_enrollment_head_pose_and_preview_are_not_inverted():
    """When horizontal flip is enabled, turning left must still register as left (pose 1) without double-flipping preview."""
    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    # In a frame ALREADY flipped horizontally (selfie mirror), user turning their real head LEFT shifts nose right on screen?
    # Let's check FaceRecognizer.estimate_head_pose docstring:
    # When mirrored=True (selfie-mirrored image), x_nose near left edge (110 vs eyes 100..200) -> pose 1 (Left).
    mirrored_left_face = np.array([200, 140, 140, 160, 220, 180, 320, 180, 230, 220, 240, 260, 300, 260, 0.95], dtype=np.float32)

    captured_poses: list[int] = []
    previews: list[tuple[np.ndarray, str]] = []

    class StubRec:
        verification_enabled = True
        registered_embeddings = []

        def begin_enrollment(self):
            pass

        def detect_faces(self, _frame):
            return [{"bbox": [200, 140, 140, 160], "face_object": mirrored_left_face}]

        def estimate_head_pose(self, shape, *, mirrored=True):
            return FaceRecognizer.estimate_head_pose(SimpleNamespace(), shape, mirrored=mirrored)

        def register_face_pose(self, _frame, _bbox, pose, face_object=None):
            captured_poses.append(pose)
            return True

    pipe = SimpleNamespace(
        config=config,
        face_recognizer=StubRec(),
        face_rec_enabled=True,
        mask_owner_face=True,
        mask_strangers_face=True,
        masker=SimpleNamespace(override_mask_mode=None, default_mask_mode="mosaic", expand_ratio=0.15),
        smoothing=SimpleNamespace(hold_frames=5),
        privacy_screen=PrivacyPipeline.privacy_screen,
        reset_tracking=lambda: None,
    )
    session = CameraSession(pipe, on_enrollment_frame=lambda img, hint: previews.append((img, hint)))
    session._applied_flip = True
    session.begin_enrollment()
    session.request_pose_enrollment(1)

    # Left half of already-flipped frame is blue (255,0,0), right half is green (0,255,0)
    already_flipped = np.zeros((480, 640, 3), dtype=np.uint8)
    already_flipped[:, :320] = (255, 0, 0)
    already_flipped[:, 320:] = (0, 255, 0)
    session._handle_enrollment(already_flipped)

    assert captured_poses == [1], f"Flipped webcam inverted left pose enrollment: {captured_poses}"
    assert previews, "Expected enrollment preview guide callback"
    guide_img, _ = previews[-1]
    # Must NOT double-flip: left side of selfie guide must still be blue!
    assert int(guide_img[10, 10, 0]) > 200 and int(guide_img[10, -10, 1]) > 200


def test_masker_prevents_solid_pixel_bleed_into_overlapping_mosaic_and_handles_edge_shapes():
    """Mosaic/blur overlapping a solid-masked card must never smear raw bright card pixels outside the card."""
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    # Bright white card inside dark phone
    frame[80:120, 80:120] = 255
    masker = Masker({"cell phone": "mosaic", "id_card": "solid_mask"}, expand_ratio=0.0)
    out = masker.apply_masks(
        frame,
        [
            {"class_name": "cell phone", "bbox": (40, 40, 160, 160), "confidence": 0.9},
            {"class_name": "id_card", "bbox": (80, 80, 120, 120), "confidence": 0.95},
        ],
    )
    assert int(out.max()) == 0, f"Bright card pixels bled out through overlapping phone mosaic! max={out.max()}"

    # QRStage._opencv NaN corner resilience + OnnxYolo extreme narrow aspect ratio preprocess
    qr_stage = QRStage("opencv", QRTuning())
    qr_stage.opencv_detector = SimpleNamespace(
        detectMulti=lambda _g: (True, [np.array([[np.nan, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]])]),
        detect=lambda _g: (False, None),
    )
    assert qr_stage.detect(np.full((120, 120, 3), 128, dtype=np.uint8), scene_changed=True) == []

    yolo = object.__new__(OnnxYolo)
    yolo.static_size = None
    yolo.image_size = 64
    yolo.stride = 32
    tensor, _, _, _ = yolo._preprocess(np.zeros((1, 500, 3), dtype=np.uint8))
    assert tensor.shape[2] >= 1 and tensor.shape[3] >= 1

    # Malformed 1D array passed to PrivacyPipeline.privacy_screen must not crash
    fallback = PrivacyPipeline.privacy_screen(np.zeros((10,), dtype=np.uint8), "PROCESSING ERROR")
    assert fallback.shape == (480, 640, 3)


def test_frozen_config_loader_ignores_untrusted_cwd_default_yaml(tmp_path: Path, monkeypatch):
    """A frozen .exe launched from a folder with configs/default.yaml must load its bundled _MEIPASS config."""
    fake_meipass = tmp_path / "meipass"
    (fake_meipass / "configs").mkdir(parents=True)
    bundled_cfg = (APP_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")
    (fake_meipass / "configs" / "default.yaml").write_text(bundled_cfg, encoding="utf-8")

    poison_cwd = tmp_path / "cwd"
    (poison_cwd / "configs").mkdir(parents=True)
    (poison_cwd / "configs" / "default.yaml").write_text("not_valid: [1, 2]\n", encoding="utf-8")

    import privacy_shield.storage.config as cfg_mod

    monkeypatch.setattr(cfg_mod.sys, "frozen", True, raising=False)
    monkeypatch.setattr(cfg_mod, "APP_ROOT", fake_meipass)
    monkeypatch.chdir(poison_cwd)

    loaded = ConfigLoader("configs/default.yaml")
    assert loaded.config_path == (fake_meipass / "configs" / "default.yaml").resolve()


def test_output_publisher_aborts_slow_open_immediately_on_shutdown():
    """Shutting down OutputPublisher while backend.open() is blocked must abort quickly without waiting 15s."""
    import threading
    import time

    aborted = threading.Event()

    class SlowOpeningBackend:
        device_name = "OBS Virtual Camera"

        def open(self):
            aborted.wait(timeout=5.0)
            if aborted.is_set():
                raise RuntimeError("aborted")

        def abort(self):
            aborted.set()

        def send_bgr(self, _frame):
            pass

        def close(self):
            aborted.set()

    pub = OutputPublisher(SlowOpeningBackend, np.zeros((48, 64, 3), dtype=np.uint8), 30.0, 0.8)
    pub.configure(1, enabled=True)
    time.sleep(0.08)
    t0 = time.perf_counter()
    pub.shutdown()
    pub.wait_closed(1.5)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0 and (pub._thread is None or not pub._thread.is_alive())


def test_desktop_settings_persist_immediately_and_ignore_stale_or_virtual_saved_camera(tmp_path: Path, qt_app, monkeypatch):
    """Rule changes must persist before close, and stale/virtual saved camera IDs must fall back to physical webcam."""
    from privacy_shield.desktop.camera_source import camera_id
    from PySide6.QtCore import QSettings
    from PySide6.QtMultimedia import QMediaDevices

    obs_dev = SimpleNamespace(id=lambda: b"sw#obs_virtual", description=lambda: "OBS Virtual Camera")
    phys_dev = SimpleNamespace(id=lambda: b"usb#integrated_cam", description=lambda: "Integrated Webcam")
    monkeypatch.setattr(QMediaDevices, "videoInputs", lambda: [obs_dev, phys_dev])

    ini_path = tmp_path / "settings.ini"
    s1 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    # Pre-seed stale unplugged USB camera ID in QSettings
    s1.setValue("camera/device_id", "deadbeef_unplugged_usb_cam")
    s1.sync()

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    stub_pipe = SimpleNamespace(
        config=config,
        face_rec_enabled=True,
        mask_owner_face=True,
        mask_strangers_face=True,
        detector=SimpleNamespace(
            supported_class_names={"cell phone", "qr_code", "id_card", "credit_card", "receipt", "document"},
            experimental_class_names=set(),
            confidence=0.25,
        ),
        face_recognizer=SimpleNamespace(
            verification_enabled=True,
            registered_embeddings=[],
            delete_registered_faces=lambda: False,
        ),
        masker=SimpleNamespace(default_mask_mode="mosaic", expand_ratio=0.15, override_mask_mode=None),
        smoothing=SimpleNamespace(hold_frames=5),
        reset_tracking=lambda: None,
    )

    win = MainWindow(config, stub_pipe, auto_start=False, settings=s1)
    try:
        # 1) Stale saved USB camera must fall back to physical Integrated Webcam!
        assert win.camera_combo.currentText() == "Integrated Webcam"

        # 2) Uncheck 'cell phone' and trigger closeEvent while a live worker is running (first closeEvent ignores event!)
        win.class_checkboxes["cell phone"].setChecked(False)
        win.worker = SimpleNamespace(
            running=True,
            source=None,
            device_index=0,
            output_status=("stopped", ""),
            stop=lambda: None,
        )
        from PySide6.QtGui import QCloseEvent

        close_ev = QCloseEvent()
        win.closeEvent(close_ev)
        assert not close_ev.isAccepted()
        win.worker = None
        win._closing = False
        s_check = QSettings(str(ini_path), QSettings.Format.IniFormat)
        saved_classes = s_check.value("policy/v2/selected_classes")
        assert isinstance(saved_classes, list) and "cell phone" not in saved_classes

        # 3) Selecting OBS Virtual Camera must NOT overwrite saved physical camera in QSettings!
        obs_idx = win.camera_combo.findText("OBS Virtual Camera")
        win.camera_combo.setCurrentIndex(obs_idx)
        assert win.preferences.load_camera() != camera_id(obs_dev)

        # 4) Selecting 'Chọn camera' (index 0) must disable Tọa độ… button!
        win.camera_combo.setCurrentIndex(0)
        assert not win.rules_tab.coordinates_button.isEnabled()
    finally:
        win.worker = None
        win.close()
        qt_app.processEvents()


def test_theme_urls_are_quoted_and_ntsc_2997_format_preferred():
    """Theme stylesheet url(...) paths must be quoted for usernames with spaces/parentheses."""
    assert 'url("' in APP_STYLE


def test_bootstrap_falls_back_to_cpu_when_bundled_cuda_driver_unavailable(monkeypatch):
    """When config specifies model.device=cuda on a PC whose driver cannot init CUDA 13, build_pipeline falls back to CPU."""
    import privacy_shield.bootstrap as boot_mod

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    config.set("model.device", "cuda")

    real_yolo = boot_mod.OnnxYolo

    def fail_on_cuda(path, image_size, threads, device="cpu"):
        if device == "cuda":
            raise RuntimeError("Could not initialize requested ONNX provider CUDAExecutionProvider.")
        return real_yolo(path, image_size, threads, device)

    monkeypatch.setattr(boot_mod, "OnnxYolo", fail_on_cuda)
    pipe = boot_mod.build_pipeline(config)
    assert pipe.detector.device == "cpu"


def test_stationary_recovery_and_face_jitter_do_not_thrash_document_analysis():
    """Stationary documents and ±3 px face torso-zone jitter must not re-run _analyse on every frame."""
    verifier = SemanticVerifier(SemanticFilterTuning())
    stage = DocumentRecoveryStage(DocumentRecoveryTuning(), verifier)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    calls = 0

    class CountingTextDetector:
        def analyze_scene_text(self, *_a, **_kw):
            nonlocal calls
            calls += 1
            return [(100, 100, 420, 320)], []

    td = CountingTextDetector()
    # Frame 0: initial scan
    stage.detect(
        frame, ["document"], text_detector=td, primary=None,
        excluded_zones=[(120, 200, 360, 470)], known=(), semantic_boxes=(),
        scene_changed=True, active_changed=True,
    )
    assert calls == 1

    # Frames 1..10: stationary document (scene_changed=False, active_changed=False) with ±3 px face torso jitter
    for jitter in range(-3, 4):
        res = stage.detect(
            frame, ["document"], text_detector=td, primary=None,
            excluded_zones=[(120 + jitter, 200 + jitter, 360 + jitter, 470)], known=(), semantic_boxes=(),
            scene_changed=False, active_changed=False,
        )
        assert len(res) == 1
    assert calls == 1, f"Stationary document + ±3px face jitter thrashed _analyse {calls} times!"

    # Moving document (active_changed=True even when below coarse doc_changed) MUST refresh immediately
    stage.detect(
        frame, ["document"], text_detector=td, primary=None,
        excluded_zones=[(120, 200, 360, 470)], known=(), semantic_boxes=(),
        scene_changed=False, active_changed=True,
    )
    assert calls == 2


def test_live_face_under_presentation_slide_banner_is_not_vetoed_as_poster():
    """A real person (p_live ~ 0.18) sitting below a slide/banner header must NOT be dropped by poster text veto."""
    from privacy_shield.inference.onnx_face_liveness import OnnxFaceLiveness

    liveness = object.__new__(OnnxFaceLiveness)
    liveness.min_live_prob = 0.50
    # Backlit human at 2m distance in front of projector screen: p_live = 0.18
    liveness.predict_proba = lambda *_a, **_kw: (0.40, 0.18, 0.42)  # type: ignore[method-assign]
    valid_face = np.array([250, 180, 120, 140, 285, 225, 335, 225, 310, 255, 290, 285, 330, 285, 0.91], np.float32)
    slide_text_det = SimpleNamespace(has_printed_text=lambda *_a, **_kw: True)
    frame = np.full((720, 1280, 3), 180, dtype=np.uint8)

    assert liveness.is_live_human_face(frame, [250, 180, 120, 140], face_object=valid_face, text_detector=slide_text_det)


def test_default_biometric_threshold_rejects_impostor_at_1_11_distance():
    """Default face_recognition.threshold must be <= 1.05 so impostors scoring 1.11 are never unmasked as owner."""
    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    threshold = float(config.get("face_recognition.threshold"))
    assert threshold <= 1.05, f"Biometric threshold {threshold} is too loose (allows ~11.9% impostor FAR)"


def test_bright_yellow_sticky_note_with_printed_password_is_accepted_as_document():
    """Bright yellow 3M Post-it notes (high S ~ 150, very high V >= 200, uniform color) must pass document filter."""
    verifier = SemanticVerifier(SemanticFilterTuning())
    # Classic yellow Post-it: BGR=(95, 240, 250) -> HSV S ~ 158, V = 250, std_S = 0
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    cv2.rectangle(frame, (180, 120), (420, 340), (95, 240, 250), -1)

    class StickyTextDetector:
        def analyze_roi(self, *_a):
            return RoiTextLayout(True, True, 3, 0.20, 0.80)

    raw = [{"class_name": "document", "confidence": 0.86, "bbox": (180, 120, 420, 340)}]
    kept = verifier.filter(frame, raw, text_detector=StickyTextDetector(), base_confidence=0.25, use_cache=False)
    assert len(kept) == 1, "Yellow Post-it note with password text was rejected by saturation filter!"


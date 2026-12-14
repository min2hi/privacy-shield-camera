"""TDD tests for the 4-pillar Semantic AI Privacy Engine (YuNetOnnx, OnnxTextDetector, Semantic Fusion)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from privacy_shield.inference.yunet_onnx import YuNetOnnx
from privacy_shield.storage.config import APP_ROOT

YUNET_PATH = APP_ROOT / "models" / "optimized" / "yunet-dynamic.onnx"
YUNET_SHA256 = "fc6ab92974553b78965b3d9ae2529a8f29d4a85607e2415c7160778ea0925491"
TEXT_MODEL_PATH = APP_ROOT / "models" / "optimized" / "text_detection_db.onnx"
TEXT_MANIFEST_PATH = APP_ROOT / "models" / "optimized" / "text_detection_db.manifest.json"


def test_yunet_onnx_accepts_threads_and_validates_device():
    detector = YuNetOnnx(YUNET_PATH, YUNET_SHA256, threads=2, device="cpu")
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    assert detector.detect(blank) is None

    with pytest.raises(ValueError, match="cpu or cuda"):
        YuNetOnnx(YUNET_PATH, YUNET_SHA256, threads=1, device="tpu")


def test_onnx_text_detector_enforces_manifest_sha256(tmp_path):
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector

    bad_manifest = tmp_path / "bad.manifest.json"
    payload = json.loads(TEXT_MANIFEST_PATH.read_text(encoding="utf-8"))
    payload["model_sha256"] = "0" * 64
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        OnnxTextDetector(TEXT_MODEL_PATH, bad_manifest, threads=1, device="cpu")


def test_onnx_text_detector_separates_real_print_from_non_text_room_objects():
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector

    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")

    # 1. Non-text adversarial room objects: carved wooden door, 3-gang switch, framed mountain painting, plaid shirt
    room = np.full((720, 1280, 3), 238, dtype=np.uint8)
    # Wooden door panel
    cv2.rectangle(room, (60, 40), (360, 620), (70, 110, 166), -1)
    cv2.rectangle(room, (90, 80), (330, 300), (48, 80, 130), 4)
    for gx in range(100, 320, 8):
        cv2.line(room, (gx, 90), (gx, 290), (58, 96, 150), 1)
    assert text_det.has_printed_text(room, (60, 40, 360, 620)) is False

    # 3-gang electrical wall switch
    cv2.rectangle(room, (450, 300), (590, 390), (245, 245, 242), -1)
    cv2.rectangle(room, (450, 300), (590, 390), (155, 158, 162), 2)
    for sx in (475, 512, 549):
        cv2.rectangle(room, (sx, 324), (sx + 20, 366), (145, 148, 152), 1)
    assert text_det.has_printed_text(room, (450, 300, 590, 390)) is False

    # Framed landscape painting
    cv2.rectangle(room, (650, 140), (1020, 390), (55, 75, 105), -1)
    cv2.rectangle(room, (668, 158), (1002, 372), (225, 200, 155), -1)
    cv2.fillPoly(room, [np.array([[668, 372], [780, 230], [900, 372]], dtype=np.int32)], (85, 125, 80))
    cv2.circle(room, (935, 205), 22, (110, 210, 245), -1)
    assert text_det.has_printed_text(room, (650, 140, 1020, 390)) is False

    # Checkered plaid shirt
    plaid = np.full((300, 420, 3), (155, 110, 75), dtype=np.uint8)
    for y in range(0, 300, 28):
        plaid[y : y + 10, :] = (95, 65, 40)
    for x in range(0, 420, 28):
        plaid[:, x : x + 10] = (75, 50, 35)
    assert text_det.has_printed_text(plaid, (0, 0, 420, 300)) is False

    # 2. Real printed CCCD & portrait payment card -> MUST return True
    card_scene = np.full((480, 640, 3), 230, dtype=np.uint8)
    cv2.rectangle(card_scene, (180, 150), (420, 300), (72, 152, 224), -1)
    cv2.putText(card_scene, "VISA PLATINUM", (198, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (22, 30, 45), 2)
    cv2.putText(card_scene, "4532 8910 4421 9087", (198, 238), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (22, 30, 45), 2)
    cv2.putText(card_scene, "VALID 12/29", (198, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (22, 30, 45), 1)
    assert text_det.has_printed_text(card_scene, (180, 150, 420, 300)) is True


def test_closeup_text_cluster_masks_overflowing_document_but_ignores_hoodie_and_wall_poster():
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector

    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")

    # Case A: Brand-text hoodie inside excluded torso zone -> must return []
    hoodie_frame = np.full((720, 1280, 3), 236, dtype=np.uint8)
    hoodie_frame[360:720, 380:900] = (52, 62, 78)
    cv2.putText(hoodie_frame, "NORTH STUDIO", (495, 480), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (235, 238, 242), 2)
    cv2.putText(hoodie_frame, "OUTDOOR APPAREL", (485, 530), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (210, 216, 222), 2)
    cv2.putText(hoodie_frame, "ESTABLISHED 1998", (505, 575), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (190, 196, 204), 1)
    torso_zone = (350, 340, 930, 720)
    assert text_det.detect_closeup_text_documents(hoodie_frame, excluded_zones=[torso_zone]) == []

    # Case B: Motivational 2-word wall poster -> only 2 giant words, not a multi-line document -> must return []
    poster_frame = np.full((720, 1280, 3), 236, dtype=np.uint8)
    cv2.rectangle(poster_frame, (470, 120), (810, 380), (42, 46, 52), -1)
    cv2.putText(poster_frame, "FOCUS", (545, 235), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (235, 238, 242), 3)
    cv2.putText(poster_frame, "CREATE", (530, 315), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (165, 215, 185), 3)
    assert text_det.detect_closeup_text_documents(poster_frame) == []

    # Case C: Close-up printed document held right up to webcam (overflowing edges, >= 4 dense text lines on paper)
    closeup_doc = np.full((720, 1280, 3), 245, dtype=np.uint8)
    cv2.putText(closeup_doc, "HOP DONG BAO MAT THONG TIN 2026", (140, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 28, 34), 2)
    for idx in range(6):
        cv2.putText(
            closeup_doc,
            f"Dieu {idx + 1}: Khoan thanh toan tai khoan 079204009876 - Mat",
            (140, 210 + idx * 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (32, 36, 42),
            2,
        )
    clusters = text_det.detect_closeup_text_documents(closeup_doc)
    assert len(clusters) == 1
    cx1, cy1, cx2, cy2 = clusters[0]
    (line_w, _), _ = cv2.getTextSize(
        "Dieu 6: Khoan thanh toan tai khoan 079204009876 - Mat",
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        2,
    )
    assert cx1 <= 145 and cy1 <= 135 and cx2 >= 140 + line_w - 15 and cy2 >= 520


def test_detector_dual_gate_semantic_fusion_and_non_experimental_classes():
    from types import SimpleNamespace

    from privacy_shield.inference.object_detector import EXPERIMENTAL_CLASSES, Detector
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector

    # Active card & document classes must no longer be tagged as experimental
    for active_cls in ("id_card", "credit_card", "receipt", "document"):
        assert active_cls not in EXPERIMENTAL_CLASSES

    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")

    # Stub primary OnnxYolo proposing three boxes:
    # 1) A false 0.62 credit_card box on a blank wooden panel (10, 10, 200, 150) -> REJECTED by DBNet!
    # 2) A weak 0.21 credit_card box on a decorative wall poster with printed text (10, 200, 220, 440) -> REJECTED by semantic floor!
    # 3) A genuine printed id_card box at (260, 120, 520, 280) with conf=0.58 -> ACCEPTED by Dual-Gate!
    frame = np.full((480, 640, 3), 235, dtype=np.uint8)
    cv2.rectangle(frame, (10, 10), (200, 150), (72, 112, 168), -1)
    cv2.rectangle(frame, (10, 200), (220, 440), (45, 165, 225), -1)
    cv2.putText(frame, "POPEYE", (34, 255), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 30, 38), 2)
    cv2.putText(frame, "THE SAILOR", (34, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 30, 38), 2)
    cv2.rectangle(frame, (260, 120), (520, 280), (235, 242, 248), -1)
    cv2.putText(frame, "CAN CUOC CONG DAN", (276, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 25, 32), 2)
    cv2.putText(frame, "079204001234", (276, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (20, 25, 32), 2)
    cv2.putText(frame, "NGUYEN VAN A", (276, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 30, 38), 1)

    class StubOnnxYolo:
        names = {0: "id_card", 1: "credit_card", 2: "cell phone", 3: "receipt", 4: "document"}

        def detect(self, _frame, classes, _conf, _iou):
            proposals = [
                (1, {"class_name": "credit_card", "confidence": 0.62, "bbox": (10, 10, 200, 150)}),
                (1, {"class_name": "credit_card", "confidence": 0.21, "bbox": (10, 200, 220, 440)}),
                (0, {"class_name": "id_card", "confidence": 0.58, "bbox": (260, 120, 520, 280)}),
            ]
            return [item for cid, item in proposals if classes is None or cid in classes]

    det = Detector.__new__(Detector)
    det.model_path = "stub.onnx"
    det.confidence = 0.25
    det.iou = 0.45
    det.device = "cpu"
    det.image_size = 320
    det.manifest = SimpleNamespace(
        status="validated",
        supported_privacy_classes=("cell phone", "id_card", "credit_card", "receipt", "document", "qr_code"),
    )
    det.model = StubOnnxYolo()
    det._name_to_id = {v: k for k, v in StubOnnxYolo.names.items()}
    det.phone_model = None
    det.text_detector = text_det
    det.qr_backend = "zxing"
    det._qr_detector = None
    det.learned_confidence = {}
    det.learned_confidence_min_box_fraction = 0.0

    results = det.detect(frame, selected_classes=["id_card", "credit_card"])
    assert [r["class_name"] for r in results] == ["id_card"]
    assert results[0]["bbox"] == (260, 120, 520, 280)

    # Per-rule isolation: requesting ONLY credit_card must NOT cross-remap id_card into credit_card!
    only_credit = det.detect(frame, selected_classes=["credit_card"])
    assert only_credit == []


def test_onnx_face_liveness_3_tier_gate_rejects_cartoon_and_wall_artwork():
    from privacy_shield.inference.onnx_face_liveness import OnnxFaceLiveness
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
    from privacy_shield.inference.yunet_onnx import SCORE_THRESHOLD

    assert SCORE_THRESHOLD >= 0.68

    liveness_path = APP_ROOT / "models" / "optimized" / "face_liveness_minifasnet.onnx"
    liveness_manifest = APP_ROOT / "models" / "optimized" / "face_liveness_minifasnet.manifest.json"
    liveness = OnnxFaceLiveness(liveness_path, liveness_manifest, threads=2, device="cpu")
    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")

    # 1. Context crop handles near-border boxes cleanly at 80x80x3
    wall = np.full((480, 640, 3), 215, dtype=np.uint8)
    patch = liveness.crop_context_patch(wall, [5, 8, 90, 120])
    assert patch.shape == (80, 80, 3)

    # 2. Tier 1: Cartoon / Popeye low YuNet score (0.509 < 0.68) & inverted anatomy -> immediately rejected
    low_score_face = np.array([100, 80, 110, 140, 125, 115, 175, 115, 150, 145, 130, 175, 170, 175, 0.509], np.float32)
    assert liveness.is_live_human_face(wall, [100, 80, 110, 140], face_object=low_score_face) is False

    inverted_face = np.array([100, 80, 110, 140, 125, 180, 175, 180, 150, 145, 130, 115, 170, 115, 0.92], np.float32)
    assert liveness.is_live_human_face(wall, [100, 80, 110, 140], face_object=inverted_face) is False

    # 3. Tier 2: Painted flat portrait inside a rectangular wall frame -> MiniFASNetV2 rejects as 2D artwork
    cv2.rectangle(wall, (360, 70), (570, 340), (35, 38, 44), -1)
    cv2.rectangle(wall, (375, 85), (555, 325), (45, 170, 230), -1)
    cv2.circle(wall, (465, 195), 55, (180, 205, 235), -1)
    cv2.circle(wall, (445, 180), 7, (25, 25, 25), -1)
    cv2.circle(wall, (485, 180), 7, (25, 25, 25), -1)
    cv2.ellipse(wall, (465, 222), (20, 9), 0, 0, 180, (30, 30, 30), 2)
    probs = liveness.predict_proba(wall, [410, 135, 110, 130])
    assert pytest.approx(sum(probs), abs=1e-4) == 1.0
    valid_anat = np.array([410, 135, 110, 130, 445, 180, 485, 180, 465, 202, 448, 225, 482, 225, 0.89], np.float32)
    assert liveness.is_live_human_face(wall, [410, 135, 110, 130], face_object=valid_anat, text_detector=text_det) is False

    # 4. Roll-invariant anatomy: a 65-degree tilted real human head maintains valid eye->nose->mouth normal
    import math
    rad = math.radians(65.0)
    c, s = math.cos(rad), math.sin(rad)

    def rot_pt(px, py):
        dx, dy = px - 300.0, py - 240.0
        return 300.0 + dx * c - dy * s, 240.0 + dx * s + dy * c

    er = rot_pt(275, 215)
    el = rot_pt(325, 215)
    ns = rot_pt(300, 242)
    mr = rot_pt(282, 268)
    ml = rot_pt(318, 268)
    tilted_65 = np.array([230, 170, 140, 150, er[0], er[1], el[0], el[1], ns[0], ns[1], mr[0], mr[1], ml[0], ml[1], 0.88], np.float32)
    assert liveness._has_valid_landmark_anatomy(tilted_65) is True


def test_closeup_stamped_sideways_and_chest_held_documents_vs_dark_cafe_menu():
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector

    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")

    # 1. Close-up contract with a bright red company seal ("con dấu đỏ") -> MUST detect!
    stamped = np.full((720, 1280, 3), 246, dtype=np.uint8)
    cv2.putText(stamped, "QUYET DINH BO NHIEM NHAN SU 2026", (160, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (24, 28, 34), 2)
    for idx in range(5):
        cv2.putText(stamped, f"Dieu {idx+1}: Muc thu nhap va phu cap bao mat 48.500.000 VND", (160, 220 + idx * 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 34, 40), 2)
    cv2.circle(stamped, (860, 480), 68, (25, 30, 225), 5)
    cv2.circle(stamped, (860, 480), 48, (25, 30, 225), -1)
    assert len(text_det.detect_closeup_text_documents(stamped)) == 1

    # 2. 90-degree rotated (sideways) close-up document -> MUST detect via vertical pass!
    sideways = cv2.rotate(stamped, cv2.ROTATE_90_CLOCKWISE)
    assert len(text_det.detect_closeup_text_documents(sideways)) == 1

    # 3. White paper bank statement held inside torso_zone -> MUST detect (unlike dark hoodie graphic)!
    chest_paper = np.full((720, 1280, 3), 45, dtype=np.uint8)
    cv2.rectangle(chest_paper, (380, 340), (910, 715), (244, 246, 248), -1)
    for idx in range(5):
        cv2.putText(chest_paper, f"GD {idx+1}: Chuyen khoan 95.000.000 VND - TK 09876543", (405, 405 + idx * 55), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (25, 30, 36), 2)
    torso = [(320, 300, 960, 720)]
    assert len(text_det.detect_closeup_text_documents(chest_paper, excluded_zones=torso)) == 1

    # 4. Dark café blackboard menu on wall -> MUST NOT be detected as a paper document!
    cafe_board = np.full((720, 1280, 3), 160, dtype=np.uint8)
    cv2.rectangle(cafe_board, (60, 70), (420, 460), (32, 35, 38), -1)
    for idx, line in enumerate(("COFFEE MENU", "ESPRESSO 35K", "LATTE 45K", "CAPPUCCINO 45K", "BAC XIU 39K", "MATCHA 50K")):
        cv2.putText(cafe_board, line, (90, 125 + idx * 52), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (230, 220, 190), 2)
    assert text_det.detect_closeup_text_documents(cafe_board) == []

    # 5. Symmetric RoiTextLayout.spans_card_body:
    #    - Tall corner locker with top OR bottom yellow decorative poster -> spans_card_body is False!
    #    - Real portrait bank card (both upright AND 180-degree upside-down!) -> spans_card_body is True!
    locker_top = np.full((720, 1280, 3), 210, dtype=np.uint8)
    cv2.rectangle(locker_top, (930, 140), (1280, 720), (182, 106, 32), -1)
    cv2.rectangle(locker_top, (952, 162), (1252, 375), (46, 174, 236), -1)
    cv2.putText(locker_top, "POPEYE", (972, 212), cv2.FONT_HERSHEY_DUPLEX, 1.0, (25, 28, 34), 2)
    cv2.putText(locker_top, "THE SAILOR", (982, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (30, 35, 42), 2)
    assert text_det.analyze_roi(locker_top, (930, 140, 1280, 720)).spans_card_body is False

    locker_bottom = cv2.flip(locker_top, 0)
    assert text_det.analyze_roi(locker_bottom, (930, 0, 1280, 580)).spans_card_body is False

    pcard_upright = np.full((720, 1280, 3), 210, dtype=np.uint8)
    cv2.rectangle(pcard_upright, (960, 180), (1260, 660), (175, 105, 35), -1)
    cv2.putText(pcard_upright, "BANK PLATINUM", (985, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 248, 252), 2)
    for idx, grp in enumerate(("5123", "8944", "2019", "7731")):
        cv2.putText(pcard_upright, grp, (995, 330 + idx * 62), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (245, 248, 252), 2)
    cv2.putText(pcard_upright, "EXP 11/29", (995, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 240, 245), 2)
    assert text_det.analyze_roi(pcard_upright, (960, 180, 1260, 660)).spans_card_body is True

    pcard_inverted = cv2.rotate(pcard_upright[180:660, 960:1260], cv2.ROTATE_180)
    inv_canvas = np.full((720, 1280, 3), 210, dtype=np.uint8)
    inv_canvas[180:660, 960:1260] = pcard_inverted
    assert text_det.analyze_roi(inv_canvas, (960, 180, 1260, 660)).spans_card_body is True


def test_shared_onnx_session_factory_validates_device_and_handles_cuda_fallback(monkeypatch):
    import onnxruntime as ort
    from privacy_shield.inference.onnx_session import create_onnx_session, validate_onnx_device

    with pytest.raises(ValueError, match="cpu or cuda"):
        validate_onnx_device("vulkan")

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider"):
        create_onnx_session(YUNET_PATH, threads=1, device="cuda", strict_cuda=True)

    # Non-strict mode gracefully falls back to CPUExecutionProvider when CUDA is absent
    session = create_onnx_session(YUNET_PATH, threads=1, device="cuda", strict_cuda=False)
    assert session.get_providers() == ["CPUExecutionProvider"]


def test_fail_closed_owner_liveness_side_profile_and_phone_blindspot_guards():
    from types import SimpleNamespace

    from privacy_shield.inference.face_recognizer import FaceRecognizer
    from privacy_shield.inference.object_detector import Detector
    from privacy_shield.inference.onnx_face_liveness import OnnxFaceLiveness
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
    from privacy_shield.privacy.face_policy import face_masks
    from privacy_shield.privacy.pipeline import PrivacyPipeline

    # 1. C1: In "Che người đã đăng ký" (mask_owner=True, mask_strangers=False),
    #    an owner match whose liveness dips MUST fail-closed (verify_failed=True -> masked),
    #    whereas a non-matching stranger stays unmasked!
    rec = FaceRecognizer.__new__(FaceRecognizer)
    rec.threshold = 1.0
    owner_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    stranger_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    rec.registered_embeddings = [owner_vec]
    rec.liveness_detector = SimpleNamespace(is_live_for_biometrics=lambda *_a, **_kw: False)
    rec.extract_embedding = lambda crop: owner_vec if crop[0, 0, 0] > 128 else stranger_vec

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[10:60, 10:60] = 200  # Owner crop
    frame[10:60, 110:160] = 40  # Stranger crop
    faces = [{"bbox": [10, 10, 50, 50]}, {"bbox": [110, 10, 50, 50]}]
    masked_owner_only, _ = face_masks(rec, frame, mask_owner=True, mask_strangers=False, faces=faces)
    assert [m["bbox"] for m in masked_owner_only] == [(10, 10, 60, 60)]

    # 2. C2: Extreme side-profile upright bystander (foreshortened eye separation < 0.22 * max(w, h))
    #    passes anatomy check without wild sideways rotation!
    side_profile = np.array([200, 100, 120, 150, 270, 145, 272, 149, 294, 175, 275, 205, 286, 206, 0.86], np.float32)
    assert OnnxFaceLiveness._has_valid_landmark_anatomy(side_profile) is True

    # 3. C3: Detector with learned_confidence={"cell phone": 1.0} and phone_model=None
    #    excludes "cell phone" from supported_class_names so pipeline fails closed!
    det = Detector.__new__(Detector)
    det.model = SimpleNamespace(names={0: "id_card", 1: "cell phone"})
    det.manifest = SimpleNamespace(supported_privacy_classes=("id_card", "cell phone", "qr_code"))
    det.phone_model = None
    det.learned_confidence = {"cell phone": 1.0}
    assert "cell phone" not in det.supported_class_names

    # 4. I1: PrivacyPipeline with face masking OFF still passes torso_zones into detector when document rules are active!
    seen_zones = []

    class SpyDetector:
        supported_class_names = {"document", "cell phone"}

        def detect(self, _f, selected_classes=None):
            seen_zones.append(getattr(self, "_active_excluded_zones", ()))
            return []

    vis_face = {"bbox": [100, 40, 80, 90], "face_object": np.append(np.zeros(14, np.float32), np.float32(0.95))}
    pipe = PrivacyPipeline(
        SimpleNamespace(get=lambda _k, d=None: d),
        detector=SpyDetector(),
        face_recognizer=SimpleNamespace(registered_embeddings=[], detect_faces=lambda _f: [vis_face]),
    )
    pipe.mask_owner_face = False
    pipe.mask_strangers_face = False
    pipe.process_frame(np.zeros((360, 640, 3), dtype=np.uint8), selected_classes=["document"])
    assert seen_zones and len(seen_zones[0]) == 1

    # 5. I6: 45-degree tilted dark metal credit card passes Invariant A (not rejected as a wide-row menu board)!
    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")
    dark_card = np.full((140, 224, 3), (38, 42, 48), dtype=np.uint8)
    cv2.putText(dark_card, "VISA INFINITE", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 2)
    cv2.putText(dark_card, "4532 8910 3321 7788", (16, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 2)
    cv2.putText(dark_card, "EXP 11/29", (16, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 225, 232), 1)
    canvas = np.full((480, 640, 3), 180, dtype=np.uint8)
    rot_m = cv2.getRotationMatrix2D((112, 70), 42.0, 1.0)
    rot_m[:, 2] += [210, 160]
    warped = cv2.warpAffine(dark_card, rot_m, (640, 480))
    wmask = cv2.warpAffine(np.full((140, 224), 255, np.uint8), rot_m, (640, 480)) > 127
    canvas[wmask] = warped[wmask]
    ys, xs = np.where(wmask)
    cbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    layout = text_det.analyze_roi(canvas, cbox)
    assert layout.has_clear_text is True
    assert layout.horizontal_rows < 5


def _place_patch_rotated(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int, angle: float) -> None:
    ph, pw = patch.shape[:2]
    pad = int(np.ceil(np.hypot(pw, ph))) + 8
    buf = np.zeros((pad, pad, 3), dtype=np.uint8)
    msk = np.zeros((pad, pad), dtype=np.uint8)
    ox, oy = (pad - pw) // 2, (pad - ph) // 2
    buf[oy : oy + ph, ox : ox + pw] = patch
    msk[oy : oy + ph, ox : ox + pw] = 255
    rot = cv2.getRotationMatrix2D((pad / 2.0, pad / 2.0), angle, 1.0)
    wp = cv2.warpAffine(buf, rot, (pad, pad), flags=cv2.INTER_LINEAR)
    wm = cv2.warpAffine(msk, rot, (pad, pad), flags=cv2.INTER_NEAREST) > 127
    x1, y1 = cx - pad // 2, cy - pad // 2
    roi = canvas[y1 : y1 + pad, x1 : x1 + pad]
    roi[wm] = wp[wm]


def test_steeply_rotated_cards_receipts_documents_and_dark_cards_are_detected_while_menu_board_rejected():
    from privacy_shield.inference.object_detector import Detector
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
    from privacy_shield.storage.config import ConfigLoader

    cfg = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")
    det = Detector(
        model_path=cfg.resolve_path("model.optimized_path"),
        manifest_path=cfg.resolve_path("model.optimized_manifest_path"),
        confidence=cfg.get("model.confidence", 0.25),
        iou=cfg.get("model.iou", 0.45),
        image_size=cfg.get("model.image_size", 416),
        device="cpu",
        cpu_threads=2,
        text_detector=text_det,
        learned_confidence=cfg.get("model.learned_confidence"),
        learned_confidence_min_box_fraction=cfg.get("model.learned_confidence_min_box_fraction", 0.0),
    )

    # 1. CCCD (id_card) held at 60 deg and 90 deg in a dim room
    cccd = np.full((150, 240, 3), (235, 242, 246), dtype=np.uint8)
    cv2.rectangle(cccd, (2, 2), (237, 147), (40, 52, 65), 2)
    cv2.rectangle(cccd, (12, 12), (228, 34), (170, 68, 32), -1)
    cv2.putText(cccd, "CAN CUOC CONG DAN", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (250, 250, 250), 1)
    cv2.rectangle(cccd, (14, 46), (72, 128), (155, 165, 175), -1)
    cv2.putText(cccd, "079204009876", (82, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (22, 28, 35), 2)
    cv2.putText(cccd, "PHAM MINH TRI", (82, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 30, 38), 1)
    cv2.putText(cccd, "DOB: 15/09/2004", (82, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 30, 38), 1)

    # 2. Dark metallic credit_card in a dark room at 0 deg and 60 deg
    dark_card = np.full((142, 226, 3), (42, 48, 58), dtype=np.uint8)
    cv2.rectangle(dark_card, (2, 2), (223, 139), (90, 100, 115), 2)
    cv2.rectangle(dark_card, (18, 44), (50, 68), (145, 205, 238), -1)
    cv2.putText(dark_card, "VISA SIGNATURE", (18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 245), 1)
    cv2.putText(dark_card, "4532 8910 3321 7788", (16, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 2)
    cv2.putText(dark_card, "10/29   NGUYEN HUY", (18, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 222, 230), 1)

    # 3. Receipt at 60 deg and 90 deg
    receipt = np.full((250, 128, 3), (242, 244, 246), dtype=np.uint8)
    cv2.rectangle(receipt, (1, 1), (126, 248), (65, 72, 80), 2)
    cv2.putText(receipt, "HOA DON", (22, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 28, 32), 2)
    for idx in range(7):
        cv2.putText(receipt, f"SP{idx+1}   {15+idx*12},000", (10, 56 + idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 35, 40), 1)
    cv2.putText(receipt, "TONG: 245,000", (10, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20, 25, 30), 1)

    # 4. A4 Document at 60 deg and 90 deg
    doc = np.full((260, 196, 3), (245, 247, 249), dtype=np.uint8)
    cv2.rectangle(doc, (2, 2), (193, 257), (55, 62, 70), 2)
    cv2.putText(doc, "HOP DONG LAO DONG", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (22, 25, 30), 2)
    for idx in range(9):
        cv2.putText(doc, f"Dieu {idx+1}: Thong tin mat 2026", (12, 60 + idx * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (35, 40, 46), 1)

    cases = [
        ("id_card", cccd, 60.0),
        ("id_card", cccd, 90.0),
        ("credit_card", dark_card, 0.0),
        ("credit_card", dark_card, 60.0),
        ("receipt", receipt, 60.0),
        ("receipt", receipt, 90.0),
        ("document", doc, 60.0),
        ("document", doc, 90.0),
    ]
    for cls_name, patch, angle in cases:
        scene = np.full((720, 1280, 3), (32, 35, 38), dtype=np.uint8)
        _place_patch_rotated(scene, patch, 640, 360, angle)
        det.reset_caches()
        res = det.detect(scene, selected_classes=[cls_name])
        assert any(r["class_name"] == cls_name for r in res), f"Missed {cls_name} at angle={angle}: got {res}"

    # 5. Dark square 6-row café wall menu board must be rejected even if YOLO conf > 0.72!
    cafe_menu = np.full((720, 1280, 3), 150, dtype=np.uint8)
    cv2.rectangle(cafe_menu, (50, 70), (350, 390), (32, 36, 38), -1)
    cv2.rectangle(cafe_menu, (54, 74), (346, 386), (95, 82, 62), 2)
    cv2.putText(cafe_menu, "COFFEE MENU", (95, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 220, 185), 2)
    for idx, item in enumerate(("ESPRESSO .... 35K", "AMERICANO ... 40K", "LATTE ....... 45K", "CAPPUCCINO .. 45K", "BAC XIU ..... 39K", "MATCHA ...... 50K")):
        cv2.putText(cafe_menu, item, (72, 158 + idx * 36), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 228, 220), 1)
    det.reset_caches()
    assert det.detect(cafe_menu, selected_classes=["id_card", "credit_card", "receipt", "document"]) == []


def test_diagonal_42deg_closeup_overflowing_document_and_416_phone_config():
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
    from privacy_shield.storage.config import ConfigLoader

    cfg = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    assert int(cfg.get("model.phone_reference.image_size", 0)) >= 416

    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")
    doc = np.full((960, 1280, 3), 245, dtype=np.uint8)
    cv2.putText(doc, "SAO KE NGAN HANG BAO MAT 2026", (180, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (24, 28, 34), 2)
    for idx in range(6):
        cv2.putText(
            doc,
            f"GD {idx + 1}: Chuyen khoan 185.000.000 VND - TK 0792040098",
            (180, 300 + idx * 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.74,
            (30, 34, 40),
            2,
        )
    rot = cv2.getRotationMatrix2D((640.0, 480.0), 42.0, 1.0)
    diagonal = cv2.warpAffine(doc, rot, (1280, 720), borderValue=(245, 245, 245))
    clusters = text_det.detect_closeup_text_documents(diagonal)
    assert len(clusters) >= 1


def test_face_recognizer_recovers_sideways_90deg_roll_and_extreme_dark_faces(tmp_path):
    from privacy_shield.inference.face_recognizer import FaceRecognizer
    from privacy_shield.inference.onnx_face_liveness import OnnxFaceLiveness

    liveness = OnnxFaceLiveness(
        APP_ROOT / "models" / "optimized" / "face_liveness_minifasnet.onnx",
        APP_ROOT / "models" / "optimized" / "face_liveness_minifasnet.manifest.json",
        threads=2,
        device="cpu",
    )
    rec = FaceRecognizer(
        model_dir=APP_ROOT / "models",
        registered_face_path=tmp_path / "face.npy",
        yunet_model=(YUNET_PATH, YUNET_SHA256, 2, "cpu"),
        liveness_detector=liveness,
        device="cpu",
        cpu_threads=2,
    )
    # Generate a realistic synthetic human face patch from DemoVideoCapture / verified face or check real YuNet face
    # Wait: let's test YuNet roll & dark LUT recovery deterministically using a real YuNet-detectable face!
    # Load an upright image where YuNet detects 1 face, or stub optimized_detector to verify 90-deg coordinate & landmark unrotation + dark LUT!
    calls = []

    def fake_yunet(img):
        calls.append((img.shape, round(float(img.mean()), 1)))
        h, w = img.shape[:2]
        # Case 1: Only detect when gamma-lifted (mean > 35) OR rotated sideways (h > w)!
        if h > w and img[0, 0, 0] != 0:
            # Upright face inside rotated portrait frame at (60, 80, 70, 90)
            return np.array([[60, 80, 70, 90, 80, 110, 110, 110, 95, 130, 82, 150, 108, 150, 0.91]], dtype=np.float32)
        if float(img.mean()) > 40.0 and img[10, 10, 0] > 35:
            return np.array([[120, 60, 80, 100, 145, 95, 175, 95, 160, 118, 148, 140, 172, 140, 0.90]], dtype=np.float32)
        return None

    rec.optimized_detector = type("StubYuNet", (), {"detect": staticmethod(fake_yunet)})()
    rec.liveness_detector = None

    # A. Extreme dark room (intensity = 18 -> raw mean=18 <= 40 fails primary pass, LUT gamma-lift boosts 18 -> ~66 > 40!)
    dark_frame = np.full((360, 640, 3), 18, dtype=np.uint8)
    dark_faces = rec.detect_faces(dark_frame)
    assert len(dark_faces) == 1

    # B. Normal-brightness sideways-lying head (intensity = 65 -> raw upright fails, 90-deg rotated portrait h > w succeeds and unrotates bbox + landmarks!)
    sideways_frame = np.full((360, 640, 3), 65, dtype=np.uint8)
    sideways_frame[10, 10] = 10  # keep primary upright pass returning None
    side_faces = rec.detect_faces(sideways_frame)
    assert len(side_faces) == 1
    bx, by, bw, bh = side_faces[0]["bbox"]
    assert 0 <= bx < 640 and 0 <= by < 360 and bw > 40 and bh > 40

    # C. Rejected 0-deg artifact (score 0.52 < 0.68) + inverted 90-CW artifact must NOT preempt valid 90-CCW face!
    def fake_yunet_cw_head(img):
        h, w = img.shape[:2]
        if w > h:
            # Bogus 0-deg shadow rejected by liveness anatomy score gate (0.52 < 0.68)
            return np.array([[10, 10, 50, 50, 20, 25, 40, 25, 30, 35, 22, 45, 38, 45, 0.52]], dtype=np.float32)
        if img[0, -1, 0] == 199:
            # 90-CW turned a 90-CW head into 180-deg upside-down (eyes y=155 BELOW mouth y=105)
            return np.array([[60, 80, 70, 90, 80, 155, 110, 155, 95, 130, 82, 105, 108, 105, 0.95]], dtype=np.float32)
        # 90-CCW restored the 90-CW head upright (eyes y=110 ABOVE mouth y=150)
        return np.array([[60, 80, 70, 90, 80, 110, 110, 110, 95, 130, 82, 150, 108, 150, 0.93]], dtype=np.float32)

    rec.optimized_detector = type("StubYuNetCW", (), {"detect": staticmethod(fake_yunet_cw_head)})()
    rec.liveness_detector = type(
        "StubLive",
        (),
        {"is_live_human_face": staticmethod(lambda _f, _b, face_object=None, **_k: float(face_object[14]) >= 0.68)},
    )()
    cw_head_frame = np.full((360, 640, 3), 75, dtype=np.uint8)
    cw_head_frame[0, 0] = 199  # moves to top-right [0, -1] under ROTATE_90_CLOCKWISE
    recovered_cw = rec.detect_faces(cw_head_frame)
    assert len(recovered_cw) == 1
    assert float(recovered_cw[0]["face_object"][14]) == pytest.approx(0.93, abs=1e-4)


def test_simultaneous_two_opposite_angle_tilted_documents_and_bright_wall_blurred_qr():
    from privacy_shield.inference.object_detector import Detector
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
    from privacy_shield.inference.qr_regions import find_qr_regions
    from privacy_shield.storage.config import ConfigLoader

    cfg = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    text_det = OnnxTextDetector(TEXT_MODEL_PATH, TEXT_MANIFEST_PATH, threads=2, device="cpu")
    det = Detector(
        model_path=cfg.resolve_path("model.optimized_path"),
        manifest_path=cfg.resolve_path("model.optimized_manifest_path"),
        confidence=cfg.get("model.confidence", 0.25),
        iou=cfg.get("model.iou", 0.45),
        image_size=cfg.get("model.image_size", 416),
        device="cpu",
        cpu_threads=2,
        text_detector=text_det,
        learned_confidence=cfg.get("model.learned_confidence"),
    )

    # 1. Two differently tilted documents in the SAME frame (-55 deg CCCD on left + +55 deg receipt on right)
    cccd = np.full((150, 240, 3), (235, 242, 246), dtype=np.uint8)
    cv2.rectangle(cccd, (2, 2), (237, 147), (40, 52, 65), 2)
    cv2.rectangle(cccd, (12, 12), (228, 34), (170, 68, 32), -1)
    cv2.putText(cccd, "CAN CUOC CONG DAN", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (250, 250, 250), 1)
    cv2.rectangle(cccd, (14, 46), (72, 128), (155, 165, 175), -1)
    cv2.putText(cccd, "079204009876", (82, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (22, 28, 35), 2)
    cv2.putText(cccd, "PHAM MINH TRI", (82, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 30, 38), 1)

    dark_card = np.full((142, 226, 3), (42, 48, 58), dtype=np.uint8)
    cv2.rectangle(dark_card, (2, 2), (223, 139), (90, 100, 115), 2)
    cv2.rectangle(dark_card, (18, 44), (50, 68), (145, 205, 238), -1)
    cv2.putText(dark_card, "VISA SIGNATURE", (18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 245), 1)
    cv2.putText(dark_card, "4532 8910 3321 7788", (16, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 2)
    cv2.putText(dark_card, "10/29   NGUYEN HUY", (18, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 222, 230), 1)

    dual_scene = np.full((720, 1280, 3), (34, 37, 42), dtype=np.uint8)
    _place_patch_rotated(dual_scene, cccd, 340, 360, -60.0)
    _place_patch_rotated(dual_scene, dark_card, 940, 360, 60.0)
    found = det.detect(dual_scene, selected_classes=["id_card", "credit_card"])
    found_classes = {d["class_name"] for d in found}
    assert {"id_card", "credit_card"} <= found_classes, f"Expected both id_card and credit_card, got {found}"

    # 2. Motion-blurred dense QR code placed directly on a bright white paper/wall background (242)
    bright_wall = np.full((540, 960, 3), 242, dtype=np.uint8)
    raw_qr = cv2.QRCodeEncoder_create().encode("VIETQR-970436-0011223344")
    qr_patch = cv2.cvtColor(cv2.resize(raw_qr, (116, 116), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    bright_wall[200:316, 420:536] = qr_patch
    blurred_wall = cv2.blur(bright_wall, (9, 1))
    assert len(find_qr_regions(blurred_wall)) >= 1





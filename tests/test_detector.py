"""Unit tests for privacy_shield.inference.object_detector module."""
import numpy as np
import pytest


def fake_box(cls_id, conf, xyxy, names):
    return {"class_name": names[cls_id], "confidence": conf, "bbox": tuple(xyxy), "class_id": cls_id}


class FakeYOLOModel:
    """Deterministic backend honouring the OnnxYolo ``detect`` contract."""
    def __init__(self):
        self.names = {0: "cell phone", 1: "person", 2: "id_card"}
        self.boxes = [(0, 0.85, [100, 100, 200, 200]), (1, 0.70, [300, 300, 400, 400])]

    def detect(self, frame, classes, confidence, iou):
        return [
            fake_box(cls_id, conf, xyxy, self.names)
            for cls_id, conf, xyxy in self.boxes
            if classes is None or cls_id in classes
        ]


def make_detector_with_fake_model():
    """Create a Detector around an injected fake YOLO backend."""
    from privacy_shield.inference.object_detector import Detector
    return Detector.from_backend(FakeYOLOModel(), image_size=640)


def test_detect_returns_all_classes():
    det = make_detector_with_fake_model()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = det.detect(frame)
    assert len(results) == 2
    assert results[0]["class_name"] == "cell phone"
    assert results[1]["class_name"] == "person"


def test_detect_filters_selected_classes():
    det = make_detector_with_fake_model()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = det.detect(frame, selected_classes=["cell phone"])
    assert len(results) == 1
    assert results[0]["class_name"] == "cell phone"
    assert results[0]["confidence"] == pytest.approx(0.85, abs=0.01)


def test_phone_reference_adds_detections_only_when_requested(monkeypatch):
    from types import SimpleNamespace

    detector = make_detector_with_fake_model()
    detector._name_to_id = {"cell phone": 0, "person": 1, "id_card": 2}
    primary_calls = []
    phone_calls = []

    def predict(frame, classes, confidence, iou):
        primary_calls.append(set(classes))
        names = detector.model.names
        available = [
            fake_box(2, 0.90, [30, 40, 80, 70], names),
            fake_box(0, 0.83, [95, 109, 145, 172], names),
        ]
        return [box for box in available if box["class_id"] in classes]

    def detect_phone(frame, classes, confidence, iou):
        phone_calls.append((classes, confidence, iou))
        return [{"class_name": "cell phone", "confidence": 0.80, "bbox": (100, 110, 140, 170)}]

    monkeypatch.setattr(detector.model, "detect", predict)
    detector.phone_model = SimpleNamespace(names={67: "cell phone"}, detect=detect_phone)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = detector.detect(frame, {"id_card", "cell phone"}, use_heuristics=False)
    assert [item["class_name"] for item in result] == ["id_card", "cell phone", "cell phone"]
    assert primary_calls == [{0, 2}]
    assert phone_calls == [([67], 0.25, 0.45)]

    assert [item["class_name"] for item in detector.detect(frame, {"id_card"})] == ["id_card"]
    assert [item["class_name"] for item in detector.detect(frame, {"cell phone"})] == ["cell phone", "cell phone"]
    assert primary_calls == [{0, 2}, {2}, {0}]
    assert len(phone_calls) == 2


def test_calibrated_confidence_applies_only_to_the_primary_model(monkeypatch):
    detector = make_detector_with_fake_model()
    detector.learned_confidence = {"credit_card": 0.50}
    detector.learned_confidence_min_box_fraction = 0.20
    detector.model.names[1] = "credit_card"
    monkeypatch.setattr(detector, "_detect_qr_and_cards", lambda frame, selected, **_kw: [
        {"class_name": "credit_card", "bbox": (1, 2, 20, 25), "confidence": 0.40}
    ])
    detector.model.boxes = [(1, 0.49, [0, 0, 320, 120]), (1, 0.40, [40, 60, 90, 90])]

    result = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert [item["bbox"] for item in result] == [(40, 60, 90, 90), (1, 2, 20, 25)]


def test_detect_returns_xyxy_bbox():
    det = make_detector_with_fake_model()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = det.detect(frame)
    bbox = results[0]["bbox"]
    assert len(bbox) == 4
    x1, y1, x2, y2 = bbox
    assert x1 < x2
    assert y1 < y2


def test_detect_no_model_returns_empty():
    det = make_detector_with_fake_model()
    det.model = None
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    results = det.detect(frame)
    assert results == []


def test_supported_class_names():
    det = make_detector_with_fake_model()
    names = det.supported_class_names
    assert "cell phone" in names
    assert "person" in names


@pytest.fixture(scope="module")
def semantic_detector():
    from privacy_shield.inference.object_detector import Detector
    from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
    from privacy_shield.storage.config import APP_ROOT, ConfigLoader

    config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
    text_det = OnnxTextDetector(
        config.resolve_path("model.text_detector.path"),
        config.resolve_path("model.text_detector.manifest_path"),
        threads=2,
        device="cpu",
    )
    return Detector(
        model_path=config.resolve_path("model.optimized_path"),
        manifest_path=config.resolve_path("model.optimized_manifest_path"),
        confidence=config.get("model.confidence", 0.25),
        iou=config.get("model.iou", 0.45),
        image_size=config.get("model.image_size", 416),
        device="cpu",
        cpu_threads=2,
        text_detector=text_det,
        learned_confidence=config.get("model.learned_confidence"),
        learned_confidence_min_box_fraction=config.get("model.learned_confidence_min_box_fraction", 0.0),
    )


def test_semantic_detector_detects_card_and_rejects_skin_and_border_blobs(semantic_detector):
    import cv2

    # 1. Valid card in center with printed text lines -> detected as id_card
    card_frame = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.rectangle(card_frame, (200, 180), (420, 320), (235, 238, 240), -1)
    cv2.rectangle(card_frame, (200, 180), (420, 320), (36, 45, 58), 2)
    cv2.rectangle(card_frame, (210, 190), (410, 210), (160, 68, 34), -1)
    for idx, y in enumerate(range(232, 305, 22)):
        cv2.putText(card_frame, f"ID NO 07920{idx}", (220, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (30, 35, 42), 1)
    card_res = semantic_detector.detect(card_frame, selected_classes=["id_card"])
    assert len(card_res) >= 1
    assert card_res[0]["class_name"] == "id_card"

    # 2. Vertical blob touching top/bottom frame border or containing skin tone -> rejected
    person_frame = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.rectangle(person_frame, (180, 0), (440, 480), (140, 165, 215), -1)
    person_res = semantic_detector.detect(
        person_frame, selected_classes=["id_card", "credit_card", "receipt", "document"]
    )
    assert person_res == []


def test_demo_video_capture_and_semantic_card_detection(semantic_detector):
    from privacy_shield.camera.capture import DemoVideoCapture

    cap = DemoVideoCapture(width=640, height=480)
    assert cap.isOpened()
    ok, frame = cap.read()
    assert ok is True
    assert frame is not None
    assert frame.shape == (480, 640, 3)

    extra = semantic_detector.detect(frame, selected_classes=["id_card", "credit_card", "receipt"])
    detected_classes = {d["class_name"] for d in extra}
    assert len(extra) >= 2
    assert detected_classes & {"id_card", "credit_card", "receipt"}
    cap.release()
    assert not cap.isOpened()


def test_small_rotated_payment_card_in_dim_light_gets_an_opaque_mask(semantic_detector):
    import cv2
    from privacy_shield.privacy.masking import Masker

    frame = np.full((480, 640, 3), (38, 42, 48), dtype=np.uint8)
    bounds = np.float32([(255, 200), (385, 200), (385, 282), (255, 282)])
    rotation = cv2.getRotationMatrix2D((320, 241), 21, 1)
    cv2.rectangle(frame, (255, 200), (385, 282), (62, 118, 175), -1)
    cv2.rectangle(frame, (255, 200), (385, 282), (25, 32, 42), 2)

    blank = cv2.warpAffine(frame, rotation, (640, 480), borderValue=(38, 42, 48))
    assert semantic_detector.detect(blank, ["credit_card"]) == []

    for y in (222, 240, 258, 272):
        cv2.putText(frame, "4532 8910", (266, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 245), 1)
    patterned = cv2.warpAffine(frame, rotation, (640, 480), borderValue=(38, 42, 48))
    detections = semantic_detector.detect(patterned, ["credit_card"])
    masked = Masker(expand_ratio=0.18).apply_masks(patterned, detections)
    corners = cv2.transform(bounds[None], rotation)[0]
    left, top = np.floor(corners.min(axis=0)).astype(int)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int)
    assert np.all(masked[top:bottom, left:right] == 0, axis=2).mean() >= 0.95


def test_printed_card_on_textured_background_with_occluded_corner(semantic_detector):
    import cv2
    from privacy_shield.privacy.masking import Masker

    scene = np.full((360, 640, 3), 52, dtype=np.uint8)
    for x in range(-360, 650, 32):
        cv2.line(scene, (x, 0), (x + 360, 359), (150, 150, 150), 3)
    cv2.rectangle(scene, (180, 100), (435, 255), (225, 232, 238), -1)
    cv2.rectangle(scene, (180, 100), (435, 255), (38, 46, 58), 2)
    cv2.ellipse(scene, (185, 225), (36, 15), -28, 0, 360, (130, 145, 180), -1)
    assert not semantic_detector.detect(scene, ["id_card"])
    for y in range(132, 232, 22):
        cv2.putText(scene, "ID SAMPLE 01234", (205, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (24, 24, 24), 2)
    detections = semantic_detector.detect(scene, ["id_card"])
    masked = Masker(expand_ratio=0.15).apply_masks(scene, detections)
    assert not masked[125:218, 210:389].any()
    assert np.array_equal(masked[:30], scene[:30])


@pytest.mark.parametrize("left", [140, 2, -22])
def test_edge_entering_printed_card_with_matching_rule_enabled(semantic_detector, left):
    import cv2
    from privacy_shield.privacy.masking import Masker

    frame = np.full((320, 480, 3), 58, dtype=np.uint8)
    right = left + 205
    cv2.rectangle(frame, (left, 90), (right, 218), (68, 142, 224), -1)
    cv2.rectangle(frame, (left, 90), (right, 218), (28, 36, 48), 2)
    cv2.rectangle(frame, (left + 18, 125), (left + 48, 148), (148, 208, 238), -1)
    assert semantic_detector.detect(frame, ["credit_card"]) == []
    cv2.putText(frame, "VISA CARD", (left + 18, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 32, 45), 1)
    cv2.putText(frame, "4111 2222 3333", (left + 18, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 32, 45), 2)
    cv2.putText(frame, "EXP 12/29", (left + 18, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 32, 45), 1)
    detections = semantic_detector.detect(frame, ["credit_card"])
    output = Masker(expand_ratio=0.15).apply_masks(frame, detections)
    assert detections and all(d["class_name"] == "credit_card" for d in detections)
    assert not output[100:210, max(0, left + 10):right - 10].any()


@pytest.mark.parametrize("angle", [-23, 18])
def test_rotated_dim_identity_card_requires_printed_detail(semantic_detector, angle):
    import cv2

    frame = np.full((480, 640, 3), 48, dtype=np.uint8)
    cv2.rectangle(frame, (210, 170), (430, 310), (215, 224, 232), -1)
    cv2.rectangle(frame, (210, 170), (430, 310), (35, 42, 52), 2)
    cv2.rectangle(frame, (218, 178), (422, 198), (155, 70, 35), -1)
    rotation = cv2.getRotationMatrix2D((320, 240), angle, 1)

    def detect():
        rotated = cv2.warpAffine(frame, rotation, (640, 480), borderValue=(48, 48, 48))
        return semantic_detector.detect(rotated, ["id_card"])

    assert detect() == []
    for y in (222, 248, 274, 296):
        cv2.putText(frame, "ID TEST 0381", (224, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (20, 24, 30), 1)
    assert any(detection["class_name"] == "id_card" for detection in detect())


def test_two_readable_qr_codes_receive_separate_opaque_masks():
    import cv2
    from privacy_shield.privacy.masking import Masker

    detector = make_detector_with_fake_model()
    detector._name_to_id = {"cell phone": 0}
    encoder = cv2.QRCodeEncoder_create()
    reader = cv2.QRCodeDetector()
    frame = np.full((720, 1280, 3), 190, dtype=np.uint8)
    regions = []
    cases = [((80, 80), "TEST-ONE"), ((768, 356), "TEST-TWO")]
    for (x, y), text in cases:
        qr = cv2.copyMakeBorder(encoder.encode(text), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
        qr = np.repeat(np.repeat(qr, 8, axis=0), 8, axis=1)
        height, width = qr.shape
        region = np.s_[y:y + height, x:x + width]
        frame[region] = qr[:, :, None]
        regions.append(region)
        assert reader.detectAndDecode(frame[region])[0] == text

    detections = detector.detect(frame, ["qr_code"])
    assert [detection["class_name"] for detection in detections] == ["qr_code", "qr_code"]
    masker = Masker(class_mask_presets={"qr_code": "solid_mask"}, expand_ratio=0.15)
    protected = masker.apply_masks(frame, detections)
    assert all(not reader.detectAndDecode(protected[region])[0] for region in regions)


@pytest.mark.parametrize("classes", [("qr_code",), ("qr_code", "document")])
def test_zxing_does_not_reactivate_geometry_only_qr_detection(classes, monkeypatch):
    from privacy_shield.inference import qr_regions

    class InvalidQRGeometry:
        def detectMulti(self, _frame):
            pytest.fail("The selected ZXing scanner has already examined the frame")

    detector = make_detector_with_fake_model()
    detector.qr_stage.opencv_detector = InvalidQRGeometry()
    monkeypatch.setattr(qr_regions, "find_qr_regions", lambda _: [])
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)

    assert detector._detect_qr_and_cards(frame, classes) == []


@pytest.mark.parametrize(("size", "blur"), [(126, (11, 1)), (155, (1, 13))])
def test_motion_blurred_qr_is_covered_alongside_a_sharp_code(size, blur):
    import cv2
    from privacy_shield.inference.qr_regions import _scan
    from privacy_shield.privacy.masking import Masker

    detector = make_detector_with_fake_model()
    detector._name_to_id = {"cell phone": 0}
    frame = np.full((540, 960, 3), 90, dtype=np.uint8)
    encoder = cv2.QRCodeEncoder_create()

    def make_qr(payload, side):
        border = cv2.copyMakeBorder(encoder.encode(payload), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        return cv2.resize(border, (side, side), interpolation=cv2.INTER_NEAREST)

    frame[156:156 + size, 438:438 + size] = make_qr("LOCAL-17" if size == 155 else "IND-42", size)[:, :, None]
    frame = cv2.blur(frame, blur)
    assert not _scan(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    frame[304:448, 136:280] = make_qr("SHARP-CODE", 144)[:, :, None]
    regions = detector.detect(frame, ["qr_code"])
    assert len(regions) == 2
    assert all(set(region) == {"class_name", "confidence", "bbox", "source"} for region in regions)
    protected = Masker().apply_masks(frame, regions)
    for roi in (protected[156:156 + size, 438:438 + size], protected[304:448, 136:280]):
        assert np.all(roi == 0, axis=2).mean() >= 0.98


def test_qr_recovery_rejects_dense_printed_text_without_finder_patterns():
    import cv2
    from privacy_shield.inference.qr_regions import find_qr_regions

    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    frame[150:326, 210:386] = 230
    for y in range(169, 323, 12):
        cv2.putText(frame, "DEMO 012345   67890", (216, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (17, 17, 17), 1)
    for source in (frame, cv2.blur(frame, (11, 3))):
        assert find_qr_regions(source) == []


def test_semantic_rejects_wooden_door_panels_and_room_wall_corners(semantic_detector):
    import cv2

    rng = np.random.default_rng(7)
    noise = rng.integers(-6, 7, size=(720, 1280, 3), dtype=np.int16)
    room = np.clip(np.full((720, 1280, 3), (240, 242, 244), dtype=np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.rectangle(room, (352, 8), (1268, 676), (165, 165, 165), 3)
    cv2.rectangle(room, (120, 0), (500, 684), (72, 112, 168), -1)
    for top, bottom in ((28, 224), (248, 444), (468, 660)):
        cv2.rectangle(room, (152, top), (468, bottom), (50, 82, 132), 4)
        cv2.rectangle(room, (176, top + 18), (444, bottom - 18), (92, 134, 188), 3)
        for gx in range(184, 438, 7):
            cv2.line(room, (gx, top + 22), (gx, bottom - 22), (60, 98, 152), 1)
    cv2.rectangle(room, (600, 260), (920, 455), (68, 108, 164), -1)
    cv2.rectangle(room, (628, 282), (892, 433), (48, 80, 128), 3)
    for gx in range(636, 886, 6):
        cv2.line(room, (gx, 288), (gx, 427), (58, 96, 150), 1)

    detections = semantic_detector.detect(
        room, selected_classes=["id_card", "credit_card", "receipt", "document", "qr_code"]
    )
    assert detections == [], f"Expected zero false positives on wooden door and room walls, got {detections}"


def test_semantic_detects_portrait_held_colored_payment_card(semantic_detector):
    import cv2

    frame = np.full((720, 1280, 3), 232, dtype=np.uint8)
    x, y, w, h = 540, 230, 142, 224
    cv2.rectangle(frame, (x, y), (x + w, y + h), (188, 118, 42), -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (35, 45, 58), 2)
    cv2.putText(frame, "BANK CARD", (x + 14, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 250), 1)
    for idx, line in enumerate(("4532", "8910", "4421", "9087")):
        cv2.putText(frame, line, (x + 18, y + 82 + idx * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 250), 2)

    detections = semantic_detector.detect(frame, selected_classes=["credit_card"])
    assert any(item["class_name"] == "credit_card" for item in detections), (
        f"Expected portrait colored payment card to be detected, got {detections}"
    )


def _render_tilted_phone_scene(*, angle: float, mirrored: bool, include_qr: bool) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    canvas = np.full((720, 1280, 3), (24, 26, 28), dtype=np.uint8)
    # Background wardrobe / door panels in dim room (must never trigger QR false positives)
    cv2.rectangle(canvas, (180, 140), (420, 690), (155, 160, 165), -1)
    cv2.line(canvas, (300, 140), (300, 690), (85, 90, 95), 3)

    phone = np.full((340, 220, 3), (24, 26, 28), dtype=np.uint8)
    # Dark phone chassis + glowing 19.5:9 OLED display
    cv2.rectangle(phone, (36, 24), (184, 316), (35, 38, 44), -1)
    cv2.rectangle(phone, (44, 36), (176, 304), (236, 230, 238), -1)
    # App header bar & bottom CTA button (shifts screen aspect ratio & contour fill when tilted)
    cv2.rectangle(phone, (44, 36), (176, 82), (148, 152, 138), -1)
    cv2.putText(phone, "Trang chu", (58, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (242, 245, 242), 1)
    cv2.rectangle(phone, (56, 256), (164, 294), (72, 148, 225), -1)

    qr_quad = np.float32([(70, 126), (150, 126), (150, 206), (70, 206)])
    if include_qr:
        encoder = cv2.QRCodeEncoder_create()
        payload = "00020101021238570010A00000072701270006970436011319038291047215204000053037045802VN6304"
        raw_qr = encoder.encode(payload)
        qr_img = cv2.resize(raw_qr, (80, 80), interpolation=cv2.INTER_AREA)
        qr_bgr = cv2.cvtColor(qr_img, cv2.COLOR_GRAY2BGR)
        # Center payment app logo occluding ~18% of central codewords
        cv2.rectangle(qr_bgr, (33, 33), (47, 47), (245, 245, 245), -1)
        cv2.rectangle(qr_bgr, (35, 35), (45, 45), (140, 95, 210), -1)
        phone[126:206, 70:150] = qr_bgr
    else:
        for idx, y in enumerate(range(118, 236, 16)):
            cv2.putText(phone, f"ITEM {idx:02d} 125K", (54, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (42, 42, 48), 1)

    # Finger grip indenting screen bezel + webcam optical bloom
    cv2.circle(phone, (42, 165), 16, (108, 128, 162), -1)
    cv2.circle(phone, (180, 120), 15, (108, 128, 162), -1)
    phone = cv2.GaussianBlur(phone, (3, 3), 0.85)

    rot = cv2.getRotationMatrix2D((110.0, 170.0), angle, 1.0)
    rot[0, 2] += 780.0 - 110.0
    rot[1, 2] += 360.0 - 170.0
    warped_mask = cv2.warpAffine(
        np.where(np.any(phone != (24, 26, 28), axis=2), 255, 0).astype(np.uint8),
        rot,
        (1280, 720),
        flags=cv2.INTER_NEAREST,
    )
    warped_phone = cv2.warpAffine(phone, rot, (1280, 720), flags=cv2.INTER_LINEAR, borderValue=(24, 26, 28))
    active = warped_mask > 0
    canvas[active] = warped_phone[active]
    mapped_qr = cv2.transform(qr_quad[None], rot)[0]

    if mirrored:
        canvas = cv2.flip(canvas, 1)
        mapped_qr[:, 0] = 1280.0 - mapped_qr[:, 0]
    return canvas, mapped_qr


@pytest.mark.parametrize(("angle", "mirrored"), [(42.0, False), (138.0, False), (228.0, False), (138.0, True)])
def test_rotated_dense_phone_screen_qr_is_masked_without_phone_rule(angle, mirrored):
    import cv2
    from privacy_shield.privacy.masking import Masker

    detector = make_detector_with_fake_model()
    detector._name_to_id = {"cell phone": 0}
    scene, qr_corners = _render_tilted_phone_scene(angle=angle, mirrored=mirrored, include_qr=True)

    detections = detector.detect(scene, selected_classes=["qr_code"])
    assert len(detections) == 1, f"Expected 1 qr_code detection at angle={angle} mirrored={mirrored}, got {detections}"
    assert detections[0]["class_name"] == "qr_code"

    protected = Masker(class_mask_presets={"qr_code": "solid_mask"}, expand_ratio=0.15).apply_masks(scene, detections)
    qr_poly_mask = np.zeros(scene.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(qr_poly_mask, np.round(qr_corners).astype(np.int32), 255)
    qr_pixels = protected[qr_poly_mask > 0]
    assert np.all(qr_pixels == 0, axis=1).mean() >= 0.96
    wardrobe_slice = np.s_[:, 830:] if mirrored else np.s_[:, :450]
    assert np.array_equal(protected[wardrobe_slice], scene[wardrobe_slice])


def test_rotated_phone_ui_without_qr_is_not_detected_as_qr_code():
    from privacy_shield.inference.qr_regions import find_qr_regions

    scene, _ = _render_tilted_phone_scene(angle=138.0, mirrored=False, include_qr=False)
    assert find_qr_regions(scene) == []





def test_runtime_rejects_training_checkpoints(tmp_path):
    """The runtime must never fall back to a training framework (license and size)."""
    from privacy_shield.inference.object_detector import Detector

    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="ONNX"):
        Detector(model_path=checkpoint)


def test_detector_assets_requires_matching_onnx_export(tmp_path):
    from types import SimpleNamespace

    from privacy_shield.bootstrap import detector_assets

    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"weights")
    paths = {"model.path": checkpoint, "model.optimized_path": tmp_path / "missing.onnx",
             "model.optimized_manifest_path": tmp_path / "missing.json"}
    config = SimpleNamespace(resolve_path=lambda key, default=None: paths.get(key))
    with pytest.raises(FileNotFoundError, match="export_onnx_model"):
        detector_assets(config)


def test_runtime_package_does_not_import_ultralytics():
    import subprocess
    import sys
    from pathlib import Path

    app_root = Path(__file__).resolve().parents[1] / "privacy-shield-app"
    code = (
        "import sys; import privacy_shield.bootstrap, privacy_shield.camera.session; "
        "sys.exit(1 if any(m.split('.')[0] in {'ultralytics', 'torch'} for m in sys.modules) else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=app_root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_unselected_phone_suppresses_overlapping_card_and_document_false_positives(monkeypatch):
    """When 'cell phone' is unchecked, a phone screen must not be masked as a card/document,
    while an on-screen QR code and a real card beside the phone are still masked."""
    from types import SimpleNamespace

    from privacy_shield.inference import qr_regions
    from privacy_shield.inference.object_detector import Detector

    phone_calls = []

    class PrimaryBackend:
        names = {0: "id_card", 1: "credit_card", 2: "cell phone", 3: "receipt", 4: "document"}

        def __init__(self):
            self.proposals = [
                # False credit_card hallucinated on the dark Messenger phone screen
                (1, {"class_name": "credit_card", "confidence": 0.61, "bbox": (413, 3, 778, 651)}),
                # Real ID card held separately next to the phone
                (0, {"class_name": "id_card", "confidence": 0.78, "bbox": (60, 220, 280, 360)}),
            ]

        def detect(self, _frame, classes, _conf, _iou):
            return [dict(item) for cid, item in self.proposals if classes is None or cid in classes]

    def detect_phone(_frame, classes, _conf, _iou):
        phone_calls.append(classes)
        return [{"class_name": "cell phone", "confidence": 0.90, "bbox": (411, 10, 763, 648)}]

    primary = PrimaryBackend()
    phone_ref = SimpleNamespace(names={67: "cell phone"}, detect=detect_phone)
    det = Detector.from_backend(
        primary,
        phone_model=phone_ref,
        learned_confidence={"cell phone": 1.0},
    )
    # Place a small QR inside the phone screen; QR must still be masked when qr_code is selected!
    monkeypatch.setattr(qr_regions, "find_qr_regions", lambda _f: [(500, 240, 620, 360)])

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    selected = ["qr_code", "id_card", "credit_card", "receipt", "document"]
    results = det.detect(frame, selected_classes=selected)

    assert [(r["class_name"], r["bbox"]) for r in results] == [
        ("id_card", (60, 220, 280, 360)),
        ("qr_code", (500, 240, 620, 360)),
    ]
    assert len(phone_calls) == 1

    # Lazy check: when there are NO card/document candidates, phone_model is not called at all.
    phone_calls.clear()
    primary.proposals = []
    det.reset_caches()
    only_qr = det.detect(frame, selected_classes=selected)
    assert [(r["class_name"], r["bbox"]) for r in only_qr] == [("qr_code", (500, 240, 620, 360))]
    assert phone_calls == []


def test_dark_portrait_chat_phone_is_not_masked_as_card_when_phone_rule_disabled():
    """Real ONNX pipeline: a portrait dark-mode chat phone UI (Messenger-like rows) must not
    trigger a credit_card/id_card mask when 'cell phone' is unchecked."""
    import cv2
    from privacy_shield.bootstrap import build_pipeline
    from privacy_shield.storage.config import APP_ROOT, ConfigLoader

    pipeline = build_pipeline(ConfigLoader(APP_ROOT / "configs" / "default.yaml"))
    canvas = np.full((720, 1280, 3), (122, 126, 130), dtype=np.uint8)
    phone = np.full((570, 290, 3), (20, 22, 26), dtype=np.uint8)
    cv2.rectangle(phone, (4, 4), (285, 565), (75, 80, 88), 3)
    cv2.rectangle(phone, (14, 18), (276, 552), (14, 15, 18), -1)
    cv2.putText(phone, "10:54", (26, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 225, 230), 1)
    cv2.putText(phone, "messenger", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 248), 2)
    for idx, y in enumerate(range(150, 520, 38)):
        cv2.circle(phone, (40, y + 8), 14, (120, 130, 145), -1)
        cv2.putText(phone, f"Contact {idx + 1:02d}", (66, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (232, 236, 240), 1)
        cv2.putText(
            phone, f"Tin nhan thu {idx + 1} luc 10:{20 + idx}", (66, y + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (155, 162, 170), 1,
        )
    canvas[75:645, 495:785] = phone

    selected = ["qr_code", "id_card", "credit_card", "receipt", "document"]
    assert pipeline.detector.detect(canvas, selected_classes=selected) == []


def test_identified_document_is_not_relabeled_as_card_or_receipt_when_document_rule_disabled():
    """When a visible-boundary A4 sheet is identified as 'document' while 'document' is unchecked,
    it must not be relabeled into 'receipt', 'id_card' or 'credit_card'; whereas an unclassifiable
    edge-overflowing close-up sheet still fails safe under CLOSEUP_PRIORITY."""
    import cv2
    from privacy_shield.bootstrap import build_pipeline
    from privacy_shield.storage.config import APP_ROOT, ConfigLoader

    pipeline = build_pipeline(ConfigLoader(APP_ROOT / "configs" / "default.yaml"))
    scene = np.full((720, 1280, 3), (70, 75, 84), dtype=np.uint8)
    a4 = np.full((340, 250, 3), (244, 246, 248), dtype=np.uint8)
    cv2.rectangle(a4, (2, 2), (247, 337), (60, 65, 72), 2)
    cv2.putText(a4, "TAI LIEU HOP", (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (22, 25, 30), 2)
    for idx in range(9):
        cv2.putText(
            a4, f"Muc {idx + 1}: Noi dung bao cao ky thuat", (16, 72 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, (35, 40, 46), 1,
        )
    scene[190:530, 515:765] = a4

    assert pipeline.detector.detect(scene, selected_classes=["receipt", "id_card", "credit_card", "qr_code"]) == []
    pipeline.detector.reset_caches()
    with_doc = pipeline.detector.detect(scene, selected_classes=["document"])
    assert any(d["class_name"] == "document" for d in with_doc)


def test_cross_class_nms_prevents_runner_up_class_leak_when_winning_class_disabled():
    """OnnxYolo per-class NMS can emit both 'receipt' (0.91) and 'document' (0.66) on the exact same
    physical sheet. When 'receipt' is unchecked, the dominated runner-up 'document' ghost must not leak."""
    from privacy_shield.inference.object_detector import Detector
    from privacy_shield.inference.onnx_yolo import OnnxYolo

    class OverlappingOnnxYolo(OnnxYolo):
        def __init__(self):
            self.names = {0: "id_card", 1: "credit_card", 2: "cell phone", 3: "receipt", 4: "document"}

        def detect(self, _frame, classes, _conf, _iou):
            proposals = [
                (3, {"class_name": "receipt", "confidence": 0.91, "bbox": (368, 219, 428, 322)}),
                (4, {"class_name": "document", "confidence": 0.66, "bbox": (366, 219, 431, 323)}),
                (0, {"class_name": "id_card", "confidence": 0.85, "bbox": (100, 120, 300, 240)}),
                (1, {"class_name": "credit_card", "confidence": 0.62, "bbox": (102, 122, 298, 239)}),
            ]
            return [dict(item) for cid, item in proposals if classes is None or cid in classes]

    det = Detector.from_backend(OverlappingOnnxYolo(), learned_confidence={"cell phone": 1.0})
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Winning classes ('receipt' and 'id_card') unchecked: dominated runner-up ghosts must NOT leak!
    runner_ups = det.detect(frame, selected_classes=["document", "credit_card"], use_heuristics=False)
    assert runner_ups == []

    # When winning classes ARE checked, they are returned normally.
    winners = det.detect(frame, selected_classes=["receipt", "id_card"], use_heuristics=False)
    assert [d["class_name"] for d in winners] == ["receipt", "id_card"]


def test_widescreen_dark_monitor_is_not_masked_as_credit_card():
    """A 16:10 dark monitor/code window in the background must not be masked as a credit card."""
    import cv2
    from privacy_shield.bootstrap import build_pipeline
    from privacy_shield.storage.config import APP_ROOT, ConfigLoader

    pipeline = build_pipeline(ConfigLoader(APP_ROOT / "configs" / "default.yaml"))
    scene = np.full((720, 1280, 3), (110, 115, 122), dtype=np.uint8)
    cv2.rectangle(scene, (80, 60), (620, 400), (25, 28, 32), -1)
    cv2.rectangle(scene, (96, 76), (604, 380), (30, 32, 38), -1)
    cv2.rectangle(scene, (310, 400), (390, 455), (45, 48, 54), -1)
    cv2.rectangle(scene, (250, 455), (450, 470), (55, 58, 64), -1)
    for idx in range(7):
        cv2.putText(
            scene, f"Menu Option {idx + 1} - Dashboard Analytics Overview", (118, 120 + idx * 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 218, 228), 1,
        )

    assert pipeline.detector.detect(scene) == []


def test_light_mode_phone_is_not_masked_as_document_when_phone_rule_disabled():
    """When 'cell phone' is unchecked, a light-mode phone screen where phone_model scores
    0.26..0.44 (>= base confidence 0.25) must still veto false 'document'/'receipt' masks."""
    from types import SimpleNamespace

    from privacy_shield.inference.object_detector import Detector

    class PrimaryBackend:
        names = {0: "id_card", 1: "credit_card", 2: "cell phone", 3: "receipt", 4: "document"}

        def detect(self, _frame, _classes, _conf, _iou):
            return [{"class_name": "document", "confidence": 0.68, "bbox": (443, 119, 761, 537)}]

    phone_ref = SimpleNamespace(
        names={67: "cell phone"},
        detect=lambda _f, _c, _conf, _iou: [
            {"class_name": "cell phone", "confidence": 0.27, "bbox": (435, 110, 765, 545)}
        ],
    )
    det = Detector.from_backend(PrimaryBackend(), phone_model=phone_ref, learned_confidence={"cell phone": 1.0})
    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    assert det.detect(frame, selected_classes=["document", "receipt", "id_card", "credit_card"], use_heuristics=False) == []

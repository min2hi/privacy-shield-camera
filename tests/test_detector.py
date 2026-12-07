"""Unit tests for privacy_shield.inference.object_detector module."""
import numpy as np
import pytest


class FakeYOLOBox:
    """Mock YOLO box result."""
    def __init__(self, cls_id, conf, xyxy):
        import torch
        self.cls = torch.tensor([cls_id]).unsqueeze(0)
        self.conf = torch.tensor([conf]).unsqueeze(0)
        self.xyxy = torch.tensor([xyxy]).unsqueeze(0)


class FakeYOLOResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeYOLOModel:
    """Mock YOLO model for deterministic testing."""
    def __init__(self):
        self.names = {0: "cell phone", 1: "person", 2: "id_card"}
    
    def predict(self, source=None, conf=0.25, iou=0.45, device="cpu", verbose=False, imgsz=640):
        # Return a fake detection: cell phone at (100,100,200,200) with conf 0.85
        boxes = [
            FakeYOLOBox(0, 0.85, [100, 100, 200, 200]),
            FakeYOLOBox(1, 0.70, [300, 300, 400, 400]),
        ]
        return [FakeYOLOResult(boxes)]


def make_detector_with_fake_model():
    """Create a Detector with injected fake YOLO model."""
    from privacy_shield.inference.object_detector import Detector
    det = object.__new__(Detector)
    det.model_path = "fake.pt"
    det.confidence = 0.25
    det.iou = 0.45
    det.device = "cpu"
    det.image_size = 640
    det.manifest = None
    det.model = FakeYOLOModel()
    return det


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
    detector._phone_class_id = 67
    primary_calls = []
    phone_calls = []

    def predict(**kwargs):
        primary_calls.append(set(kwargs["classes"]))
        available = [
            (2, FakeYOLOBox(2, 0.90, [30, 40, 80, 70])),
            (0, FakeYOLOBox(0, 0.83, [95, 109, 145, 172])),
        ]
        return [FakeYOLOResult([box for index, box in available if index in kwargs["classes"]])]

    def detect_phone(frame, classes, confidence, iou):
        phone_calls.append((classes, confidence, iou))
        return [{"class_name": "cell phone", "confidence": 0.80, "bbox": (100, 110, 140, 170)}]

    monkeypatch.setattr(detector.model, "predict", predict)
    detector.phone_model = SimpleNamespace(detect=detect_phone)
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
    monkeypatch.setattr(detector, "_detect_qr_and_cards", lambda frame, selected: [
        {"class_name": "credit_card", "bbox": (1, 2, 20, 25), "confidence": 0.40}
    ])
    monkeypatch.setattr(detector.model, "predict", lambda **kwargs: [
        FakeYOLOResult([FakeYOLOBox(1, 0.49, [0, 0, 320, 120]), FakeYOLOBox(1, 0.40, [40, 60, 90, 90])])
    ])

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


def test_heuristic_card_detects_card_and_rejects_skin_and_border_blobs():
    import cv2

    det = make_detector_with_fake_model()

    # 1. Valid card in center with printed text lines -> detected as id_card
    card_frame = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.rectangle(card_frame, (200, 180), (420, 320), (235, 238, 240), -1)
    for y in range(210, 300, 18):
        cv2.line(card_frame, (230, y), (390, y), (40, 40, 40), 2)
    card_res = det._detect_qr_and_cards(card_frame, selected_classes=["id_card"])
    assert len(card_res) == 1
    assert card_res[0]["class_name"] == "id_card"

    # 2. Vertical blob touching top/bottom frame border or containing skin tone -> rejected
    person_frame = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.rectangle(person_frame, (180, 0), (440, 480), (140, 165, 215), -1)  # BGR skin tone touching border
    person_res = det._detect_qr_and_cards(
        person_frame, selected_classes=["id_card", "credit_card", "receipt", "document"]
    )
    assert person_res == []


def test_demo_video_capture_and_heuristic_card_detection():
    from privacy_shield.camera.capture import DemoVideoCapture
    from privacy_shield.inference.object_detector import Detector

    cap = DemoVideoCapture(width=640, height=480)
    assert cap.isOpened()
    ok, frame = cap.read()
    assert ok is True
    assert frame is not None
    assert frame.shape == (480, 640, 3)

    det = Detector.__new__(Detector)
    det.confidence = 0.25
    det._qr_detector = None
    extra = det._detect_qr_and_cards(frame, selected_classes=["id_card", "credit_card", "receipt"])
    detected_classes = {d["class_name"] for d in extra}
    assert len(extra) >= 2
    assert detected_classes & {"id_card", "credit_card", "receipt"}
    cap.release()
    assert not cap.isOpened()


def test_small_rotated_payment_card_in_dim_light_gets_an_opaque_mask():
    import cv2
    from privacy_shield.privacy.masking import Masker

    detector = make_detector_with_fake_model()
    frame = np.full((480, 640, 3), (28, 28, 28), dtype=np.uint8)
    bounds = np.float32([(270, 210), (370, 210), (370, 272), (270, 272)])
    rotation = cv2.getRotationMatrix2D((320, 241), 23, 1)
    cv2.rectangle(frame, (270, 210), (370, 272), (85, 61, 17), -1)

    blank = cv2.warpAffine(frame, rotation, (640, 480), borderValue=(28, 28, 28))
    assert detector._detect_qr_and_cards(blank, ["credit_card"]) == []

    for y in (225, 235, 245, 255):
        cv2.putText(frame, "TEST 0123", (281, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (14, 14, 14), 1)
        cv2.line(frame, (339, y), (358, y), (14, 14, 14), 1)
    patterned = cv2.warpAffine(frame, rotation, (640, 480), borderValue=(28, 28, 28))
    detections = detector._detect_qr_and_cards(patterned, ["credit_card"])
    masked = Masker().apply_masks(patterned, detections)
    corners = cv2.transform(bounds[None], rotation)[0]
    left, top = np.floor(corners.min(axis=0)).astype(int)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int)
    assert np.all(masked[top:bottom, left:right] == 0, axis=2).mean() >= 0.98


def test_printed_card_on_textured_background_with_occluded_corner():
    import cv2
    from privacy_shield.privacy.masking import Masker

    detector = make_detector_with_fake_model()
    scene = np.full((360, 640, 3), 52, dtype=np.uint8)
    for x in range(-360, 650, 32):
        cv2.line(scene, (x, 0), (x + 360, 359), (150, 150, 150), 3)
    cv2.rectangle(scene, (180, 100), (435, 255), (185, 180, 165), -1)
    cv2.ellipse(scene, (185, 225), (36, 15), -28, 0, 360, (130, 145, 180), -1)
    assert not detector._detect_qr_and_cards(scene, ["id_card"])
    for y in range(130, 230, 20):
        cv2.putText(scene, "SAMPLE 01234", (210, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (24, 24, 24), 2)
    detections = detector._detect_qr_and_cards(scene, ["id_card"])
    masked = Masker().apply_masks(scene, detections)
    assert not masked[125:218, 210:389].any()
    assert np.array_equal(masked[:40], scene[:40])


@pytest.mark.parametrize("left", [140, 2, -22])
def test_coloured_printed_card_with_only_identity_rule_enabled(left):
    import cv2
    from privacy_shield.privacy.masking import Masker

    detector = make_detector_with_fake_model()
    frame = np.full((320, 480, 3), 24, dtype=np.uint8)
    right = left + 200
    cv2.rectangle(frame, (left, 90), (right, 215), (155, 90, 35), -1)
    assert detector._detect_qr_and_cards(frame, ["id_card"]) == []
    for y in range(112, 204, 16):
        cv2.putText(frame, "SAMPLE 12345", (left + 30, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (235, 230, 225), 2)
    detections = detector._detect_qr_and_cards(frame, ["id_card"])
    output = Masker().apply_masks(frame, detections)
    assert detections and all(d["class_name"] == "id_card" for d in detections)
    assert not output[90:216, max(0, left):right + 1].any()


@pytest.mark.parametrize("angle", [-23, 18])
def test_rotated_dim_identity_card_requires_printed_detail(angle):
    import cv2

    detector = make_detector_with_fake_model()
    frame = np.full((480, 640, 3), 24, dtype=np.uint8)
    cv2.rectangle(frame, (210, 170), (430, 310), (78, 80, 83), -1)
    rotation = cv2.getRotationMatrix2D((320, 240), angle, 1)

    def detect():
        rotated = cv2.warpAffine(frame, rotation, (640, 480), borderValue=(24, 24, 24))
        return detector._detect_qr_and_cards(rotated, ["id_card"])

    assert detect() == []
    for y in (195, 223, 251, 279):
        cv2.putText(frame, "ID TEST 0381", (224, y), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (14, 14, 14), 2)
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
    from privacy_shield.inference import object_detector

    class InvalidQRGeometry:
        def detectMulti(self, _frame):
            pytest.fail("The selected ZXing scanner has already examined the frame")

    detector = make_detector_with_fake_model()
    detector._qr_detector = InvalidQRGeometry()
    monkeypatch.setattr(object_detector, "find_qr_regions", lambda _: [])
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

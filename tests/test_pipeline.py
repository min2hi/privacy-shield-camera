from types import SimpleNamespace

import numpy as np
from privacy_shield.privacy.pipeline import PrivacyPipeline


def detector(names=()):
    return SimpleNamespace(supported_class_names=set(names), detect=lambda frame, selected_classes, **_kw: [])


def recognizer(matches=None):
    if matches is None:
        return SimpleNamespace(registered_embeddings=[], detect_faces=lambda _: [])
    return SimpleNamespace(
        registered_embeddings=[np.ones(1)],
        detect_faces=lambda _: [{"bbox": (x, 2, 10, 10)} for x in matches],
        verify_face_region=lambda _, face: matches[face["bbox"][0]],
    )


def pipeline_for(objects, faces=None, *, mask_owner=False, mask_strangers=False):
    pipeline = PrivacyPipeline(
        config=SimpleNamespace(get=lambda _, default=None: default),
        detector=objects,
        face_recognizer=faces or recognizer(),
    )
    pipeline.mask_owner_face = mask_owner
    pipeline.mask_strangers_face = mask_strangers
    return pipeline


def test_pipeline_exception_returns_privacy_screen_not_raw_frame():
    objects = detector(["cell phone"])

    def fail(*_, **__):
        raise RuntimeError("inference failed")

    objects.detect = fail
    pipeline = pipeline_for(objects)
    raw = np.full((80, 160, 3), 173, dtype=np.uint8)
    output, metrics = pipeline.process_frame(raw, selected_classes=["cell phone"])
    assert metrics["state"] == "error"
    assert "inference failed" in metrics["error"]
    assert output.shape == raw.shape
    assert np.any(output == 0)
    np.testing.assert_array_equal(output, pipeline.privacy_screen(np.zeros_like(raw), "PROCESSING ERROR"))


def test_privacy_screen_none_frame():
    assert PrivacyPipeline.privacy_screen(None).shape == (480, 640, 3)
    assert PrivacyPipeline.privacy_screen(None, fallback_size=(100, 200)).shape == (100, 200, 3)


def test_changing_class_policy_drops_temporal_masks():
    objects = detector(["cell phone", "laptop"])
    objects.detect = lambda frame, selected_classes, **_kw: [
        {"class_name": "cell phone", "bbox": (2, 2, 12, 12), "confidence": 0.9}
    ] if "cell phone" in selected_classes else []
    pipeline = pipeline_for(objects)
    frame = np.full((20, 20, 3), 150, dtype=np.uint8)
    _, first = pipeline.process_frame(frame, ["cell phone"])
    _, second = pipeline.process_frame(frame, ["laptop"])
    assert first["detected_count"] == 1
    assert second["detections"] == []


def visible_face():
    return {
        "bbox": (30, 24, 60, 70),
        "face_object": np.array([30, 24, 60, 70, 46, 45, 73, 44, 60, 62, 50, 77, 70, 77, 0.94]),
    }


def test_face_mask_off_filters_a_face_shaped_document_but_keeps_a_card_near_the_face():
    objects = detector(["document", "credit_card"])
    artifact = {"class_name": "document", "bbox": (28, 22, 92, 97), "confidence": 0.8, "source": "heuristic"}
    card = {"class_name": "credit_card", "bbox": (51, 72, 111, 111), "confidence": 0.8, "source": "heuristic"}
    objects.detect = lambda *_, **__: [artifact, card]
    faces = SimpleNamespace(detect_faces=lambda _: [visible_face()])
    pipeline = pipeline_for(objects, faces)
    raw = np.full((120, 160, 3), 150, dtype=np.uint8)

    processed, metrics = pipeline.process_frame(raw, ["document", "credit_card"])

    assert [region["class_name"] for region in metrics["detections"]] == ["credit_card"]
    assert tuple(processed[45, 46]) == (150, 150, 150)
    assert not processed[84:93, 56:107].any()


def test_matching_face_clears_a_held_false_object_mask():
    objects = detector(["document"])
    artifact = {"class_name": "document", "bbox": (28, 22, 92, 97), "confidence": 0.8, "source": "heuristic"}
    objects.detect = lambda frame, selected_classes, **_kw: [artifact] if frame[0, 0, 0] == 1 else []
    faces = SimpleNamespace(detect_faces=lambda frame: [visible_face()] if frame[0, 0, 0] == 2 else [])
    pipeline = pipeline_for(objects, faces)
    frames = [np.full((120, 160, 3), number, dtype=np.uint8) for number in (1, 2, 3)]

    for frame, expected_count in zip(frames, (1, 0, 0), strict=True):
        _, metrics = pipeline.process_frame(frame, ["document"])
        assert metrics["detected_count"] == expected_count


def test_face_guard_never_suppresses_qr_or_model_detections():
    objects = detector(["document", "qr_code", "cell phone"])
    region = {"bbox": (28, 22, 92, 97), "confidence": 0.8}
    objects.detect = lambda *_, **__: [
        dict(region, class_name="document", source="heuristic"),
        dict(region, class_name="qr_code", source="heuristic"),
        dict(region, class_name="cell phone"),
    ]
    pipeline = pipeline_for(objects, SimpleNamespace(detect_faces=lambda _: [visible_face()]))
    frame = np.full((120, 160, 3), 150, dtype=np.uint8)

    _, metrics = pipeline.process_frame(frame, ["document", "qr_code", "cell phone"])

    assert {item["class_name"] for item in metrics["detections"]} == {"qr_code", "cell phone"}


def test_uncertain_face_is_covered_when_identity_check_fails():
    faces = recognizer({2: (False, 1.5, True)})
    frame = np.full((40, 50, 3), 203, dtype=np.uint8)
    processed, metrics = pipeline_for(detector(), faces, mask_owner=True).process_frame(frame)
    assert metrics["detections"][0]["mask_mode"] == "solid_mask"
    assert not processed[4:10, 4:10].any()


def test_owner_only_masks_the_registered_face():
    faces = recognizer({2: (True, 0.42, False), 25: (False, 1.38, False)})
    frame = np.full((40, 50, 3), 203, dtype=np.uint8)
    processed, metrics = pipeline_for(detector(), faces, mask_owner=True).process_frame(frame)
    assert [detection["bbox"] for detection in metrics["detections"]] == [(2, 2, 12, 12)]
    assert not processed[4:10, 4:10].any()
    assert (processed[4:10, 26:32] == 203).all()


def test_only_the_closest_match_stays_visible():
    faces = recognizer({2: (True, 0.45, False), 25: (True, 0.98, False)})
    frame = np.full((40, 50, 3), 203, dtype=np.uint8)
    processed, metrics = pipeline_for(detector(), faces, mask_strangers=True).process_frame(frame)
    assert [detection["bbox"] for detection in metrics["detections"]] == [(25, 2, 35, 12)]
    assert (processed[4:10, 4:10] == 203).all()
    assert not processed[4:10, 26:32].any()


def test_unknown_required_class_returns_cover():
    frame = np.full((40, 80, 3), 200, dtype=np.uint8)
    processed, metrics = pipeline_for(detector(["cell phone"])).process_frame(frame, ["credit_card"])
    assert metrics["state"] == "degraded"
    assert metrics["unsupported_classes"] == ["credit_card"]
    np.testing.assert_array_equal(
        processed, PrivacyPipeline.privacy_screen(np.zeros_like(frame), "RULE NOT AVAILABLE")
    )

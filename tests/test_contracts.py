"""Runtime components must satisfy the shared typed contracts."""

import numpy as np
from privacy_shield.contracts import ObjectDetector
from privacy_shield.privacy.face_policy import face_masks


def test_detector_satisfies_object_detector_protocol():
    from privacy_shield.inference.object_detector import Detector

    detector = object.__new__(Detector)
    detector.model = None
    detector.manifest = None
    assert isinstance(detector, ObjectDetector)


def test_face_masks_convert_xywh_to_xyxy():
    class Recognizer:
        registered_embeddings: list = []

    faces = [{"bbox": (10, 20, 30, 40)}]
    masks, boxes = face_masks(Recognizer(), np.zeros((100, 100, 3), np.uint8), True, True, faces=faces)
    assert boxes == [(10, 20, 40, 60)]
    assert masks[0]["bbox"] == (10, 20, 40, 60)
    assert masks[0]["class_name"] == "face"

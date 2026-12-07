"""Unit tests for FaceRecognizer verify_face and pose estimation logic."""
from shutil import copyfile

import numpy as np
import pytest
from privacy_shield.inference.face_recognizer import FaceRecognizer
from privacy_shield.privacy.face_policy import face_masks
from privacy_shield.storage.config import APP_ROOT


def make_recognizer_stub():
    """Create a FaceRecognizer-like stub without loading real models."""
    from types import SimpleNamespace
    rec = SimpleNamespace()
    rec.threshold = 1.10
    rec.embedding_dimension = 512
    rec.registered_embeddings = []
    
    # Import the actual methods we want to test
    rec.verify_face = FaceRecognizer.verify_face.__get__(rec)
    rec.estimate_head_pose = FaceRecognizer.estimate_head_pose.__get__(rec)
    return rec


def test_yunet_masks_faces_without_loading_verification_model_or_template(tmp_path, monkeypatch):
    copyfile(APP_ROOT / "models" / "face_detection_yunet.onnx", tmp_path / "face_detection_yunet.onnx")
    template = tmp_path / "face.npy"
    template.write_bytes(b"old template fixture")
    with pytest.raises(FileNotFoundError, match="mobilefacenet.onnx"):
        FaceRecognizer(model_dir=tmp_path, registered_face_path=template)
    rec = FaceRecognizer(model_dir=tmp_path, registered_face_path=template, verification_enabled=False)
    assert rec.ort_session is None and rec.load_registered_face() == []
    with pytest.raises(RuntimeError, match="Đăng ký"):
        rec.begin_enrollment()
    monkeypatch.setattr(rec, "detect_faces", lambda _: [{"bbox": (10, 20, 30, 40)}])
    masks, boxes = face_masks(rec, None, mask_owner=False, mask_strangers=True)
    assert boxes == [(10, 20, 40, 60)] and masks[0]["mask_mode"] == "solid_mask"
    assert rec.delete_registered_faces() and not template.exists()


def test_verify_face_no_registered():
    rec = make_recognizer_stub()
    embedding = np.random.randn(512).astype(np.float32)
    matched, dist = rec.verify_face(embedding)
    assert matched is False
    assert dist == 999.0


def test_verify_face_match():
    rec = make_recognizer_stub()
    template = np.random.randn(512).astype(np.float32)
    template = template / np.linalg.norm(template)
    rec.registered_embeddings = [template]
    # Same embedding should match (distance ~0)
    matched, dist = rec.verify_face(template)
    assert matched is True
    assert dist < 0.01


def test_verify_face_no_match():
    rec = make_recognizer_stub()
    t1 = np.random.randn(512).astype(np.float32)
    t1 = t1 / np.linalg.norm(t1)
    t2 = -t1  # Opposite direction = max distance
    rec.registered_embeddings = [t1]
    matched, dist = rec.verify_face(t2)
    assert matched is False
    assert dist > rec.threshold


def test_estimate_head_pose_frontal():
    rec = make_recognizer_stub()
    # Simulate symmetric face landmarks (frontal)
    face = np.zeros(15, dtype=np.float32)
    face[4] = 100   # x_eye1
    face[5] = 100   # y_eye1
    face[6] = 200   # x_eye2
    face[7] = 100   # y_eye2
    face[8] = 150   # x_nose (centered)
    face[9] = 140   # y_nose
    face[11] = 180  # y_mouth1
    face[13] = 180  # y_mouth2
    pose = rec.estimate_head_pose(face)
    assert pose == 0  # Frontal


def test_estimate_head_pose_left():
    rec = make_recognizer_stub()
    face = np.zeros(15, dtype=np.float32)
    face[4] = 100
    face[5] = 100
    face[6] = 200
    face[7] = 100
    face[8] = 110   # nose very close to left eye
    face[9] = 140
    face[11] = 180
    face[13] = 180
    pose = rec.estimate_head_pose(face)
    assert pose == 1  # Left


def test_estimate_head_pose_right():
    rec = make_recognizer_stub()
    face = np.zeros(15, dtype=np.float32)
    face[4] = 100
    face[5] = 100
    face[6] = 200
    face[7] = 100
    face[8] = 195   # nose very close to right eye
    face[9] = 140
    face[11] = 180
    face[13] = 180
    pose = rec.estimate_head_pose(face)
    assert pose == 2  # Right


def test_yunet_onnx_decodes_bgr_input_and_landmarks():
    from types import SimpleNamespace

    from privacy_shield.inference.yunet_onnx import OUTPUTS, STRIDES, YuNetOnnx

    detector = YuNetOnnx.__new__(YuNetOnnx)
    detector.input_name = "input"

    def infer(names, values):
        assert names == OUTPUTS and values["input"].shape == (1, 3, 32, 64)
        np.testing.assert_array_equal(values["input"][0, :, 0, 0], [11, 22, 33])
        np.testing.assert_array_equal(values["input"][0, :, -1, -1], [0, 0, 0])
        outputs = [
            np.zeros((1, (32 // stride) * (64 // stride), channels), dtype=np.float32)
            for channels in (1, 1, 4, 10) for stride in STRIDES
        ]
        index = 9
        outputs[0][0, index, 0] = 0.81
        outputs[3][0, index, 0] = 1.0
        outputs[6][0, index, :2] = [0.5, 0.5]
        return outputs

    detector.session = SimpleNamespace(run=infer)
    frame = np.full((29, 55, 3), [11, 22, 33], dtype=np.uint8)
    detected = detector.detect(frame)

    assert detected.shape == (1, 15)
    np.testing.assert_allclose(detected[0, :4], [8, 8, 8, 8])
    np.testing.assert_allclose(detected[0, 4:14], [8, 8] * 5)
    np.testing.assert_allclose(detected[0, 14], .9)

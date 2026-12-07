from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from privacy_shield.storage import biometrics


def recognizer_without_runtime(tmp_path: Path):
    from privacy_shield.inference.face_recognizer import FaceRecognizer

    recognizer = FaceRecognizer.__new__(FaceRecognizer)
    recognizer.registered_face_path = tmp_path / "registered_face.npy"
    recognizer.model_path = tmp_path / "mobilefacenet.onnx"
    recognizer.model_path.write_bytes(b"model fixture")
    recognizer.embedding_dimension = 4
    recognizer.registered_embeddings = []
    return recognizer


def test_face_template_save_load_and_delete_lifecycle(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    recognizer.registered_embeddings = [
        np.array([1, 2, 3, 4], dtype=np.float32),
        np.array([4, 3, 2, 1], dtype=np.float32),
    ]

    assert recognizer.save_registered_faces()
    metadata_path = tmp_path / "registered_face.npy.json"
    assert not metadata_path.exists()
    _, metadata = biometrics.load_encrypted_template(recognizer.registered_face_path)
    assert metadata["schema_version"] == 1
    assert metadata["embedding_dimension"] == 4
    assert metadata["embedding_count"] == 2

    loaded = recognizer.load_registered_face()
    assert len(loaded) == 2
    np.testing.assert_array_equal(loaded[0], [1, 2, 3, 4])

    assert recognizer.delete_registered_faces()
    assert recognizer.registered_embeddings == []
    assert not recognizer.registered_face_path.exists()
    assert not metadata_path.exists()


def test_corrupt_or_wrong_dimension_template_is_rejected(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    np.save(recognizer.registered_face_path, np.ones((2, 3), dtype=np.float32))
    assert recognizer.load_registered_face() == []


def test_non_finite_embedding_is_not_saved(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    recognizer.registered_embeddings = [
        np.array([1, 2, np.nan, 4], dtype=np.float32)
    ]
    assert not recognizer.save_registered_faces()
    assert not recognizer.registered_face_path.exists()


def test_face_template_is_encrypted_at_rest(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    recognizer.registered_embeddings = [
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ]
    assert recognizer.save_registered_faces()
    raw = recognizer.registered_face_path.read_bytes()
    # Encrypted Fernet token should not have plaintext numpy magic bytes
    assert raw[:6] != b"\x93NUMPY"
    loaded = recognizer.load_registered_face()
    assert len(loaded) == 1
    np.testing.assert_array_equal(loaded[0], [1.0, 2.0, 3.0, 4.0])


def test_face_template_legacy_plaintext_backward_compatible(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    plain_array = np.array([[5.0, 6.0, 7.0, 8.0]], dtype=np.float32)
    np.save(recognizer.registered_face_path, plain_array, allow_pickle=False)
    # Verify file is plaintext .npy
    assert recognizer.registered_face_path.read_bytes()[:6] == b"\x93NUMPY"
    loaded = recognizer.load_registered_face()
    assert len(loaded) == 1
    np.testing.assert_array_equal(loaded[0], [5.0, 6.0, 7.0, 8.0])


def test_face_template_invalid_encrypted_data(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    recognizer.registered_face_path.write_bytes(b"not_a_valid_fernet_token_or_numpy")
    assert recognizer.load_registered_face() == []


def test_face_template_model_sha256_mismatch_is_rejected(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    recognizer.registered_embeddings = [
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ]
    assert recognizer.save_registered_faces()
    # Modify the model file on disk so its SHA256 no longer matches metadata
    recognizer.model_path.write_bytes(b"different model weights v2")
    assert recognizer.load_registered_face() == []


def test_legacy_sidecar_is_read_until_template_is_saved_in_the_new_format(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    sample = np.array([1, 2, 3, 4], dtype=np.float32)
    assert biometrics.save_encrypted_array(sample, recognizer.registered_face_path)
    sidecar = recognizer._metadata_path()
    sidecar.write_text(json.dumps({"embedding_dimension": 4}), encoding="utf-8")
    np.testing.assert_array_equal(recognizer.load_registered_face()[0], sample)

    recognizer.registered_embeddings = [sample]
    assert recognizer.save_registered_faces()
    sidecar.write_text(json.dumps({"embedding_dimension": 99}), encoding="utf-8")
    np.testing.assert_array_equal(recognizer.load_registered_face()[0], sample)


def test_cancel_after_failed_enrollment_save_restores_original_template(tmp_path):
    recognizer = recognizer_without_runtime(tmp_path)
    old_sample = np.array([1, 2, 3, 4], dtype=np.float32)
    recognizer.registered_embeddings = [old_sample]
    assert recognizer.save_registered_faces()
    original_bytes = recognizer.registered_face_path.read_bytes()

    recognizer.begin_enrollment()
    recognizer.registered_embeddings = [np.array([0, 0, np.nan, 0], dtype=np.float32)]
    assert not recognizer.finish_enrollment(save=True)
    assert recognizer.finish_enrollment(save=False)

    np.testing.assert_array_equal(recognizer.registered_embeddings[0], old_sample)
    assert recognizer.registered_face_path.read_bytes() == original_bytes


def test_failed_atomic_replace_keeps_previous_template_after_cancel_and_reload(tmp_path, monkeypatch):
    recognizer = recognizer_without_runtime(tmp_path)
    old_sample = np.array([1, 2, 3, 4], dtype=np.float32)
    recognizer.registered_embeddings = [old_sample]
    assert recognizer.save_registered_faces()
    original_bytes = recognizer.registered_face_path.read_bytes()
    recognizer.begin_enrollment()
    recognizer.registered_embeddings = [old_sample[::-1].copy()]

    def deny_replace(_source, _target):
        raise PermissionError("test: cannot commit template")

    with monkeypatch.context() as failure:
        failure.setattr(biometrics.os, "replace", deny_replace)
        assert not recognizer.finish_enrollment(save=True)
    assert recognizer.finish_enrollment(save=False)
    np.testing.assert_array_equal(recognizer.registered_embeddings[0], old_sample)
    np.testing.assert_array_equal(recognizer.load_registered_face()[0], old_sample)
    assert recognizer.registered_face_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob(".registered_face.npy.*"))



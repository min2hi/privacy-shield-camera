from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
from privacy_shield.bootstrap import detector_assets
from privacy_shield.inference.model_bundle import ModelManifest, sha256_file


def write_manifest(tmp_path, model_bytes=b"trusted model", classes=None):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(model_bytes)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
                "supported_privacy_classes": classes or ["cell phone"],
                "status": "development_only",
                "source": "test fixture",
            }
        ),
        encoding="utf-8",
    )
    return model_path, manifest_path


def test_manifest_validates_asset_and_runtime_classes(tmp_path):
    model_path, manifest_path = write_manifest(tmp_path)
    manifest = ModelManifest.load(manifest_path)
    manifest.validate_asset(model_path)
    manifest.validate_runtime_classes({"person", "cell phone"})
    assert manifest.supported_privacy_classes == ("cell phone",)


def test_modified_model_is_rejected(tmp_path):
    model_path, manifest_path = write_manifest(tmp_path)
    manifest = ModelManifest.load(manifest_path)
    model_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        manifest.validate_asset(model_path)


def test_declared_class_missing_from_runtime_is_rejected(tmp_path):
    _, manifest_path = write_manifest(tmp_path, classes=["id_card"])
    manifest = ModelManifest.load(manifest_path)
    with pytest.raises(ValueError, match="missing declared classes"):
        manifest.validate_runtime_classes({"cell phone"})


def test_invalid_manifest_digest_is_rejected(tmp_path):
    _, manifest_path = write_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["model_sha256"] = "not-a-digest"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256"):
        ModelManifest.load(manifest_path)


def test_learned_classes_cannot_be_supplied_only_by_image_rules(tmp_path):
    _, manifest_path = write_manifest(tmp_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["supported_privacy_classes"] = ["id_card", "qr_code"]
    payload["learned_classes"] = ["id_card"]
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = ModelManifest.load(manifest_path)
    manifest.validate_learned_classes(["id_card"])
    with pytest.raises(ValueError, match="learned_classes"):
        manifest.validate_learned_classes(["cell phone"])


def test_optimized_bundle_follows_the_configured_checkpoint(tmp_path):
    checkpoint, manifest = write_manifest(tmp_path)
    optimized = tmp_path / "model.onnx"
    optimized.write_bytes(b"exported model")
    optimized_manifest = tmp_path / "onnx-manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["source_model_sha256"] = sha256_file(checkpoint)
    payload["model_sha256"] = sha256_file(optimized)
    optimized_manifest.write_text(json.dumps(payload), encoding="utf-8")
    paths = {
        "model.path": checkpoint,
        "model.manifest_path": manifest,
        "model.optimized_path": optimized,
        "model.optimized_manifest_path": optimized_manifest,
    }
    config = SimpleNamespace(resolve_path=paths.get)

    assert detector_assets(config) == (optimized, optimized_manifest)

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    custom_checkpoint, custom_manifest = write_manifest(custom_dir, b"custom model")
    paths["model.path"] = custom_checkpoint
    paths["model.manifest_path"] = custom_manifest

    # A stale export must fail loudly instead of silently loading the training checkpoint.
    with pytest.raises(ValueError, match="export_onnx_model"):
        detector_assets(config)


def test_package_staging_relocates_candidate_and_phone_reference(tmp_path):
    import hashlib
    import json

    import yaml

    from scripts.build_exe import APP, ConfigLoader, stage_bundle

    config = ConfigLoader(APP / "configs/default.yaml")
    for asset, prefix in (
        ("candidate", "model"),
        ("phone", "model.phone_reference"),
        ("text", "model.text_detector"),
        ("liveness", "face_recognition.liveness"),
    ):
        weights = tmp_path / f"{asset}.onnx"
        manifest = tmp_path / f"{asset}.manifest.json"
        weights.write_bytes(asset.encode())
        manifest.write_text(json.dumps({
            "schema_version": 1,
            "model_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "supported_privacy_classes": ["cell phone"],
            "status": "candidate",
            "source": "unit test asset",
        }), encoding="utf-8")
        config.set(f"{prefix}.path", str(weights))
        config.set(f"{prefix}.manifest_path", str(manifest))

    optimized = tmp_path / "yunet.onnx"
    optimized.write_bytes(b"test optimized face model")
    config.set("face_recognition.yunet_onnx", {
        "path": str(optimized), "sha256": hashlib.sha256(optimized.read_bytes()).hexdigest(),
    })
    config.set("face_recognition.template_path", str(tmp_path / "private.npy"))

    work = tmp_path / "staging"
    packaged, _ = stage_bundle(config, work, without_face_verification=True)
    bundle = yaml.safe_load(packaged.read_text(encoding="utf-8"))

    assert bundle["model"]["path"] == "models/detector.onnx"
    assert bundle["model"]["phone_reference"]["path"] == "models/phone-reference.onnx"
    assert bundle["model"]["text_detector"]["path"] == "models/text-detector.onnx"
    assert bundle["face_recognition"]["liveness"]["path"] == "models/face-liveness.onnx"
    assert bundle["face_recognition"]["yunet_onnx"]["path"] == "models/face/yunet-dynamic.onnx"
    assert bundle["face_recognition"]["template_path"] == "configs/registered_face.npy"
    assert bundle["face_recognition"]["verification_enabled"] is False
    assert config.get("model.path") == str(tmp_path / "candidate.onnx")
    assert config.get("face_recognition.template_path") == str(tmp_path / "private.npy")
    assert (work / "bundle/models/detector.onnx").read_bytes() == b"candidate"
    assert (work / "bundle/models/phone-reference.onnx").read_bytes() == b"phone"
    assert (work / "bundle/models/text-detector.onnx").read_bytes() == b"text"
    assert (work / "bundle/models/face-liveness.onnx").read_bytes() == b"liveness"
    assert not (work / "bundle/models/face/mobilefacenet.onnx").exists()
    assert not (work / "bundle/models/face/face_detection_yunet.onnx").exists()

"""Deterministic environment and local-asset smoke check."""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = ROOT / "privacy-shield-app"
REQUIRED_MODULES = ("cv2", "numpy", "yaml", "PySide6", "ultralytics", "onnxruntime", "zxingcpp", "cryptography")
REQUIRED_ASSETS = (
    APP_ROOT / "configs" / "default.yaml",
    APP_ROOT / "models" / "privacy_yolov8n.pt",
    APP_ROOT / "models" / "privacy_yolov8n.manifest.json",
    APP_ROOT / "models" / "optimized" / "privacy_yolov8n.onnx",
    APP_ROOT / "models" / "optimized" / "privacy_yolov8n.manifest.json",
    APP_ROOT / "models" / "optimized" / "yolov8n.onnx",
    APP_ROOT / "models" / "optimized" / "yolov8n.manifest.json",
    APP_ROOT / "models" / "optimized" / "text_detection_db.onnx",
    APP_ROOT / "models" / "optimized" / "text_detection_db.manifest.json",
    APP_ROOT / "models" / "optimized" / "yunet-dynamic.onnx",
    APP_ROOT / "models" / "optimized" / "face_liveness_minifasnet.onnx",
    APP_ROOT / "models" / "optimized" / "face_liveness_minifasnet.manifest.json",
    APP_ROOT / "models" / "face_detection_yunet.onnx",
    APP_ROOT / "models" / "mobilefacenet.onnx",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    report: dict[str, object] = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "modules": {},
        "assets": {},
        "errors": [],
    }

    for name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(name)
            report["modules"][name] = getattr(module, "__version__", "imported")
        except Exception as exc:  # smoke report must include every failure
            report["errors"].append(f"import {name}: {exc}")

    for path in REQUIRED_ASSETS:
        if not path.is_file() or path.stat().st_size == 0:
            report["errors"].append(f"missing/empty asset: {path}")
            continue
        report["assets"][str(path.relative_to(ROOT))] = {
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }

    sys.path.insert(0, str(APP_ROOT))
    try:
        from privacy_shield.inference.face_recognizer import FaceRecognizer
        from privacy_shield.inference.model_bundle import ModelManifest
        from privacy_shield.storage.config import ConfigLoader

        config = ConfigLoader(APP_ROOT / "configs" / "default.yaml")
        for model_key, manifest_key in (
            ("model.path", "model.manifest_path"),
            ("model.optimized_path", "model.optimized_manifest_path"),
            ("model.phone_reference.path", "model.phone_reference.manifest_path"),
            ("model.text_detector.path", "model.text_detector.manifest_path"),
            ("face_recognition.liveness.path", "face_recognition.liveness.manifest_path"),
        ):
            m_path = config.resolve_path(model_key)
            man_path = config.resolve_path(manifest_key)
            if m_path and man_path:
                ModelManifest.load(man_path).validate_asset(m_path)

        yunet_dyn = config.resolve_path("face_recognition.yunet_onnx.path")
        yunet_sha = str(config.get("face_recognition.yunet_onnx.sha256", "")).lower()
        if yunet_dyn is None or sha256(yunet_dyn) != yunet_sha:
            raise ValueError("yunet-dynamic.onnx SHA256 mismatch")
        face_dir = config.resolve_path("face_recognition.model_dir", "models")
        if face_dir is None:
            raise ValueError("face_recognition.model_dir is missing")
        for fname, expected_sha in FaceRecognizer._MODEL_CHECKSUMS.items():
            if sha256(face_dir / fname) != expected_sha:
                raise ValueError(f"{fname} SHA256 mismatch")
        report["config"] = {
            "name": config.get("app.name"),
            "model_path": str(config.resolve_path("model.optimized_path")),
            "manifests_verified": True,
        }
    except Exception as exc:
        report["errors"].append(f"config: {exc}")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare a reproducible local ONNX bundle from the bundled YOLOv8n checkpoint."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

APP = Path(__file__).resolve().parents[1] / "privacy-shield-app"
sys.path.insert(0, str(APP))

from privacy_shield.inference.model_bundle import ModelManifest, sha256_file  # noqa: E402
from privacy_shield.storage.config import ConfigLoader  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=APP / "configs/default.yaml")
    args = parser.parse_args()
    config = ConfigLoader(args.config)
    checkpoint = config.resolve_path("model.path")
    original_manifest = config.resolve_path("model.manifest_path")
    destination = config.resolve_path("model.optimized_path")
    derived_manifest = config.resolve_path("model.optimized_manifest_path")
    original = ModelManifest.load(original_manifest)
    original.validate_asset(checkpoint)

    if destination.is_file() and derived_manifest.is_file():
        cached = ModelManifest.load(derived_manifest)
        if cached.source_model_sha256 == original.model_sha256:
            cached.validate_asset(destination)
            print(destination)
            return 0

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from privacy_shield.inference.onnx_yolo import OnnxYolo
    from ultralytics import YOLO

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temp = Path(directory)
        staged_checkpoint = temp / checkpoint.name
        shutil.copy2(checkpoint, staged_checkpoint)
        exported = Path(YOLO(str(staged_checkpoint)).export(
            format="onnx", dynamic=True, imgsz=config.get("model.image_size"),
            nms=False, simplify=False, opset=17, device="cpu",
        ))
        runtime = OnnxYolo(exported, config.get("model.image_size"), config.get("model.cpu_threads", 2))
        from privacy_shield.inference.object_detector import HYBRID_PRIVACY_CLASSES
        original.validate_learned_classes(runtime.names[i] for i in sorted(runtime.names))
        original.validate_runtime_classes(set(runtime.names.values()) | HYBRID_PRIVACY_CLASSES)
        manifest = {
            "schema_version": 1,
            "model_sha256": sha256_file(exported),
            "source_model_sha256": original.model_sha256,
            "supported_privacy_classes": list(original.supported_privacy_classes),
            "status": original.status,
            "source": f"{original.source} (dynamic ONNX export)",
        }
        if original.learned_classes is not None:
            manifest["learned_classes"] = list(original.learned_classes)
        staged_manifest = temp / derived_manifest.name
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        exported.replace(destination)
        staged_manifest.replace(derived_manifest)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

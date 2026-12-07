"""Assemble the desktop inference and privacy services from local resources."""

import os
from pathlib import Path

import cv2

from privacy_shield.inference.face_recognizer import FaceRecognizer
from privacy_shield.inference.model_bundle import ModelManifest, sha256_file
from privacy_shield.inference.object_detector import Detector
from privacy_shield.inference.onnx_yolo import OnnxYolo
from privacy_shield.privacy.pipeline import PrivacyPipeline
from privacy_shield.storage.config import ConfigLoader


def detector_assets(config: ConfigLoader) -> tuple[Path, Path | None]:
    chosen = config.resolve_path("model.path", "models/yolov8n.pt")
    manifest = config.resolve_path("model.manifest_path")
    if chosen is None:
        raise ValueError("model.path is required")
    optimized = config.resolve_path("model.optimized_path")
    optimized_manifest = config.resolve_path("model.optimized_manifest_path")
    if chosen.suffix.lower() == ".pt" and optimized is not None and optimized_manifest is not None:
        if optimized.is_file() and optimized_manifest.is_file():
            bundle = ModelManifest.load(optimized_manifest)
            base_digest = sha256_file(chosen)
            if bundle.source_model_sha256 == base_digest:
                if manifest is not None:
                    ModelManifest.load(manifest).validate_asset(chosen)
                return optimized, optimized_manifest
    return chosen, manifest


def build_pipeline(config: ConfigLoader) -> PrivacyPipeline:
    # Set the process-wide OpenCV policy before model and camera workers start.
    # Repeated short operations are slower when they wake the full pool between frames.
    cv2.setNumThreads(1)
    model_path, manifest_path = detector_assets(config)
    cpu_threads = config.get("model.cpu_threads", 2)
    device = config.get("model.device", "cpu")
    phone_model = None
    if config.get("model.phone_reference") is not None:
        phone_path = config.resolve_path("model.phone_reference.path")
        phone_manifest = config.resolve_path("model.phone_reference.manifest_path")
        if phone_path is None or phone_path.suffix.lower() != ".onnx" or phone_manifest is None:
            raise ValueError("The phone reference requires a local ONNX model and manifest")
        reference = ModelManifest.load(phone_manifest)
        reference.validate_asset(phone_path)
        if "cell phone" not in reference.supported_privacy_classes:
            raise ValueError("Phone reference manifest must declare the cell phone class")
        phone_model = OnnxYolo(phone_path, config.get("model.phone_reference.image_size", 320), cpu_threads, device)
        reference.validate_learned_classes(phone_model.names[index] for index in sorted(phone_model.names))
    detector = Detector(
        model_path=model_path,
        confidence=config.get("model.confidence", 0.25),
        iou=config.get("model.iou", 0.45),
        image_size=config.get("model.image_size", 320),
        device=device,
        manifest_path=manifest_path,
        cpu_threads=cpu_threads,
        phone_model=phone_model,
        learned_confidence=config.get("model.learned_confidence"),
        learned_confidence_min_box_fraction=config.get("model.learned_confidence_min_box_fraction", 0.0),
        qr_backend=config.get("model.qr_backend", "zxing"),
    )
    face_model_dir = config.resolve_path("face_recognition.model_dir", "models")
    legacy_location = "configs/registered_face.npy"
    template = config.resolve_path("face_recognition.template_path", legacy_location)
    legacy_template = None
    if config.get("face_recognition.template_path", legacy_location) == legacy_location:
        legacy_template = template
        variable = "LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"
        data_dir = Path(os.environ[variable]) if os.environ.get(variable) else Path.home() / ".local" / "share"
        template = data_dir / "PrivacyShieldCamera" / "registered_face.npy"

    yunet_path = config.resolve_path("face_recognition.yunet_onnx.path")
    yunet_model = (yunet_path, config.get("face_recognition.yunet_onnx.sha256")) if yunet_path else None
    face_recognizer = FaceRecognizer(
        threshold=config.get("face_recognition.threshold", 1.15),
        model_dir=face_model_dir,
        registered_face_path=template,
        legacy_template_path=legacy_template,
        verification_enabled=config.get("face_recognition.verification_enabled", True),
        yunet_model=yunet_model,
    )
    return PrivacyPipeline(config, detector=detector, face_recognizer=face_recognizer)

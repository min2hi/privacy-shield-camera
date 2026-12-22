"""Assemble the desktop inference and privacy services from local resources."""

import os
from pathlib import Path

import cv2
import numpy as np

from privacy_shield.inference.detection.tuning import DetectorTuning
from privacy_shield.inference.face_recognizer import FaceRecognizer
from privacy_shield.inference.model_bundle import ModelManifest, sha256_file
from privacy_shield.inference.object_detector import Detector
from privacy_shield.inference.onnx_face_liveness import OnnxFaceLiveness
from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
from privacy_shield.inference.onnx_yolo import OnnxYolo
from privacy_shield.logging_config import get_logger
from privacy_shield.privacy.pipeline import PrivacyPipeline
from privacy_shield.storage.config import ConfigLoader

logger = get_logger(__name__)


def detector_assets(config: ConfigLoader) -> tuple[Path, Path | None]:
    """Resolve the ONNX detector bundle used at runtime.

    A ``.pt`` checkpoint is only the training source of truth. The runtime never
    imports a training framework, so the checkpoint must have a matching ONNX
    export whose manifest records the checkpoint's SHA-256.
    """
    chosen = config.resolve_path("model.path", "models/optimized/yolov8n.onnx")
    manifest = config.resolve_path("model.manifest_path")
    if chosen is None:
        raise ValueError("model.path is required")
    if chosen.suffix.lower() != ".pt":
        return chosen, manifest
    optimized = config.resolve_path("model.optimized_path")
    optimized_manifest = config.resolve_path("model.optimized_manifest_path")
    if optimized is None or optimized_manifest is None:
        raise ValueError(
            f"{chosen.name} cần model.optimized_path và model.optimized_manifest_path trỏ tới bản ONNX"
        )
    if not optimized.is_file() or not optimized_manifest.is_file():
        raise FileNotFoundError(
            f"Chưa có bản ONNX cho {chosen.name}. Chạy scripts/export_onnx_model.py trước."
        )
    bundle = ModelManifest.load(optimized_manifest)
    if bundle.source_model_sha256 != sha256_file(chosen):
        raise ValueError(
            f"Bản ONNX {optimized.name} không khớp checkpoint {chosen.name}. "
            "Chạy lại scripts/export_onnx_model.py."
        )
    if manifest is not None:
        ModelManifest.load(manifest).validate_asset(chosen)
    return optimized, optimized_manifest


def _build_pipeline_on_device(config: ConfigLoader, device: str) -> PrivacyPipeline:
    model_path, manifest_path = detector_assets(config)
    cpu_threads = config.get("model.cpu_threads", 2)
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
        phone_model = OnnxYolo(phone_path, config.get("model.phone_reference.image_size", 416), cpu_threads, device)
        reference.validate_learned_classes(phone_model.names[index] for index in sorted(phone_model.names))
    text_detector = None
    if config.get("model.text_detector") is not None:
        text_path = config.resolve_path("model.text_detector.path")
        text_manifest = config.resolve_path("model.text_detector.manifest_path")
        if text_path is None or text_path.suffix.lower() != ".onnx" or text_manifest is None:
            raise ValueError("The text detector requires a local ONNX model and manifest")
        # Run fixed-canvas (192x192 / 320x192 / 192x320) DBNet on requested device (2.5-3.4x faster on CUDA).
        text_detector = OnnxTextDetector(text_path, text_manifest, cpu_threads, device)
    detector = Detector(
        model_path=model_path,
        confidence=config.get("model.confidence", 0.25),
        iou=config.get("model.iou", 0.45),
        image_size=config.get("model.image_size", 416),
        device=device,
        manifest_path=manifest_path,
        cpu_threads=cpu_threads,
        phone_model=phone_model,
        text_detector=text_detector,
        learned_confidence=config.get("model.learned_confidence"),
        learned_confidence_min_box_fraction=config.get("model.learned_confidence_min_box_fraction", 0.0),
        qr_backend=config.get("model.qr_backend", "zxing"),
        tuning=DetectorTuning.from_mapping(config.get("model.tuning")),
    )
    face_model_dir = config.resolve_path("face_recognition.model_dir", "models")
    legacy_location = "configs/registered_face.npy"
    template = config.resolve_path("face_recognition.template_path", legacy_location)
    if face_model_dir is None or template is None:
        raise ValueError("Face recognition model_dir and template_path are required")
    legacy_template = None
    if config.get("face_recognition.template_path", legacy_location) == legacy_location:
        legacy_template = template
        variable = "LOCALAPPDATA" if os.name == "nt" else "XDG_DATA_HOME"
        data_dir = Path(os.environ[variable]) if os.environ.get(variable) else Path.home() / ".local" / "share"
        template = data_dir / "PrivacyShieldCamera" / "registered_face.npy"

    yunet_path = config.resolve_path("face_recognition.yunet_onnx.path")
    yunet_model = (
        (yunet_path, config.get("face_recognition.yunet_onnx.sha256"), max(1, cpu_threads), "cpu")
        if yunet_path
        else None
    )
    liveness_detector = None
    if config.get("face_recognition.liveness") is not None:
        liveness_path = config.resolve_path("face_recognition.liveness.path")
        liveness_manifest = config.resolve_path("face_recognition.liveness.manifest_path")
        if liveness_path is None or liveness_path.suffix.lower() != ".onnx" or liveness_manifest is None:
            raise ValueError("The face liveness filter requires a local ONNX model and manifest")
        liveness_detector = OnnxFaceLiveness(
            liveness_path,
            liveness_manifest,
            max(1, cpu_threads),
            "cpu",
            min_live_prob=float(config.get("face_recognition.liveness.min_live_prob", 0.50)),
        )
    face_recognizer = FaceRecognizer(
        threshold=config.get("face_recognition.threshold", 1.04),
        model_dir=face_model_dir,
        registered_face_path=template,
        legacy_template_path=legacy_template,
        verification_enabled=config.get("face_recognition.verification_enabled", True),
        yunet_model=yunet_model,
        liveness_detector=liveness_detector,
        text_detector=text_detector,
        device=device,
        cpu_threads=max(1, cpu_threads // 2),
    )
    if device == "cuda":
        for warm_h, warm_w in ((720, 1280), (480, 640)):
            warm_buf = np.zeros((warm_h, warm_w, 3), dtype=np.uint8)
            detector.detect(warm_buf, use_heuristics=False)
            if text_detector is not None:
                text_detector.analyze_scene_text(warm_buf)
        if text_detector is not None:
            text_detector.analyze_roi(np.zeros((240, 320, 3), dtype=np.uint8), (10, 10, 200, 200))
            text_detector.analyze_scene_text(np.zeros((1280, 720, 3), dtype=np.uint8))
        if getattr(face_recognizer, "ort_session", None) is not None:
            face_recognizer.extract_embedding(np.zeros((112, 112, 3), dtype=np.uint8))
        detector.reset_caches()
    return PrivacyPipeline(config, detector=detector, face_recognizer=face_recognizer)


def build_pipeline(config: ConfigLoader) -> PrivacyPipeline:
    # Set the process-wide OpenCV policy before model and camera workers start.
    # Repeated short operations are slower when they wake the full pool between frames.
    cv2.setNumThreads(1)
    requested_device = str(config.get("model.device", "cpu"))
    try:
        return _build_pipeline_on_device(config, requested_device)
    except (RuntimeError, OSError) as exc:
        if requested_device != "cuda" or config.get("model.strict_cuda", False):
            raise
        logger.warning("CUDA initialization failed (%s); falling back to CPUExecutionProvider", exc)
        return _build_pipeline_on_device(config, "cpu")

"""Hybrid privacy detector façade: learned ONNX models plus verification stages.

The heavy lifting lives in :mod:`privacy_shield.inference.detection`; this module
wires the stages together and owns the model lifecycle (load, validate, reset).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from privacy_shield.contracts import BBox, Detection
from privacy_shield.inference.detection import (
    TEXT_VERIFIED_CLASSES,
    DetectorTuning,
    DocumentRecoveryStage,
    PrimaryModel,
    QRStage,
    SceneChangeMonitor,
    SemanticVerifier,
)
from privacy_shield.inference.detection.semantic import suppress_dominated_by_unselected
from privacy_shield.inference.model_bundle import ModelManifest
from privacy_shield.inference.onnx_text_detector import OnnxTextDetector
from privacy_shield.inference.onnx_yolo import OnnxYolo
from privacy_shield.logging_config import get_logger
from privacy_shield.privacy.temporal_smoothing import calculate_iou

logger = get_logger(__name__)

HYBRID_PRIVACY_CLASSES: frozenset[str] = TEXT_VERIFIED_CLASSES | frozenset({"qr_code"})
EXPERIMENTAL_CLASSES: frozenset[str] = frozenset({"smartphone_screen"})

__all__ = ["EXPERIMENTAL_CLASSES", "HYBRID_PRIVACY_CLASSES", "TEXT_VERIFIED_CLASSES", "Detector"]


def _overlaps_unselected_phone(
    det: Mapping[str, Any],
    phone_boxes: Sequence[BBox],
    *,
    min_iou: float,
    min_cover_ratio: float,
    min_area_ratio: float = 0.52,
) -> bool:
    box: BBox = det["bbox"]
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    cls_name = det.get("class_name")
    source = det.get("source")
    conf = float(det.get("confidence", 0.0))
    for px1, py1, px2, py2 in phone_boxes:
        if calculate_iou(box, (px1, py1, px2, py2)) >= min_iou:
            return True
        inter = max(0, min(x2, px2) - max(x1, px1)) * max(0, min(y2, py2) - max(y1, py1))
        cover = inter / area
        if cover < min_cover_ratio:
            continue
        phone_area = max(1, (px2 - px1) * (py2 - py1))
        if (
            area < phone_area * min_area_ratio
            and cls_name in {"id_card", "credit_card"}
            and source != "text_cluster"
            and conf >= 0.74
            and cover < 0.97
        ):
            continue
        return True
    return False


def _overlaps_electronic_screen(
    det: Mapping[str, Any],
    screen_boxes: Sequence[BBox],
    *,
    min_iou: float,
) -> bool:
    if not screen_boxes:
        return False
    box: BBox = det["bbox"]
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    cls_name = det.get("class_name")
    source = det.get("source")
    conf = float(det.get("confidence", 0.0))
    for sx1, sy1, sx2, sy2 in screen_boxes:
        inter = max(0, min(x2, sx2) - max(x1, sx1)) * max(0, min(y2, sy2) - max(y1, sy1))
        cover = inter / area
        if calculate_iou(box, (sx1, sy1, sx2, sy2)) < min_iou and cover < 0.75:
            continue
        screen_area = max(1, (sx2 - sx1) * (sy2 - sy1))
        if (
            area < screen_area * 0.35
            and cls_name in {"id_card", "credit_card"}
            and source != "text_cluster"
            and conf >= 0.74
        ):
            continue
        return True
    return False


class Detector:
    """Detect sensitive objects via ONNX YOLO + DBNet text verification + ZXing QR."""

    model: Any
    manifest: Any

    def __init__(
        self,
        model_path: str | Path = "models/optimized/yolov8n.onnx",
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        image_size: int = 416,
        manifest_path: str | Path | None = None,
        cpu_threads: int = 2,
        qr_backend: str = "zxing",
        phone_model: OnnxYolo | None = None,
        text_detector: OnnxTextDetector | None = None,
        learned_confidence: Mapping[str, float] | None = None,
        learned_confidence_min_box_fraction: float = 0.0,
        tuning: DetectorTuning | None = None,
    ) -> None:
        self._configure(
            confidence=confidence, iou=iou, device=device, image_size=image_size,
            qr_backend=qr_backend, phone_model=phone_model, text_detector=text_detector,
            learned_confidence=learned_confidence,
            learned_confidence_min_box_fraction=learned_confidence_min_box_fraction, tuning=tuning,
        )
        self.model_path = str(model_path)
        self.cpu_threads = cpu_threads
        self.manifest = ModelManifest.load(manifest_path) if manifest_path else None
        self.load_model()

    @classmethod
    def from_backend(
        cls,
        model: Any,
        *,
        manifest: Any = None,
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        image_size: int = 416,
        qr_backend: str = "zxing",
        phone_model: Any = None,
        text_detector: Any = None,
        learned_confidence: Mapping[str, float] | None = None,
        learned_confidence_min_box_fraction: float = 0.0,
        tuning: DetectorTuning | None = None,
    ) -> Detector:
        """Wrap an already-constructed backend honouring the ``OnnxYolo.detect`` contract.

        Used for dependency injection (tests, benchmarks, alternative runtimes). No file
        or manifest validation happens here: the caller vouches for ``model``.
        """
        detector = cls.__new__(cls)
        detector._configure(
            confidence=confidence, iou=iou, device=device, image_size=image_size,
            qr_backend=qr_backend, phone_model=phone_model, text_detector=text_detector,
            learned_confidence=learned_confidence,
            learned_confidence_min_box_fraction=learned_confidence_min_box_fraction, tuning=tuning,
        )
        detector.model_path = "<injected>"
        detector.cpu_threads = 0
        detector.manifest = manifest
        if model is not None:
            detector._bind_model(model)
        return detector

    def _configure(
        self,
        *,
        confidence: float,
        iou: float,
        device: str,
        image_size: int,
        qr_backend: str,
        phone_model: Any,
        text_detector: Any,
        learned_confidence: Mapping[str, float] | None,
        learned_confidence_min_box_fraction: float,
        tuning: DetectorTuning | None,
    ) -> None:
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.image_size = image_size
        self.engine = "onnxruntime"
        self.model = None
        self._name_to_id: dict[str, int] = {}
        self.text_detector = text_detector
        self.learned_confidence: dict[str, float] = dict(learned_confidence or {})
        self.learned_confidence_min_box_fraction = learned_confidence_min_box_fraction
        self.tuning = tuning or DetectorTuning()
        self.scene = SceneChangeMonitor(self.tuning.scene)
        self.verifier = SemanticVerifier(self.tuning.semantic)
        self.qr_stage = QRStage(qr_backend, self.tuning.qr)
        self.documents = DocumentRecoveryStage(self.tuning.documents, self.verifier)
        self.phone_model = phone_model

    @property
    def phone_model(self) -> Any:
        return self._phone_model

    @phone_model.setter
    def phone_model(self, model: Any) -> None:
        """Bind the phone reference and resolve its class id together, so they never drift."""
        phone_class_id = -1
        screen_ids: tuple[int, ...] = ()
        names = getattr(model, "names", None)
        if model is not None and isinstance(names, Mapping):
            phone_ids = [index for index, name in names.items() if name == "cell phone"]
            if len(phone_ids) != 1:
                raise ValueError("The reference model must contain exactly one cell phone class")
            phone_class_id = phone_ids[0]
            screen_ids = tuple(sorted(index for index, name in names.items() if name in {"tv", "laptop"}))
        self._phone_model = model
        self._phone_class_id = phone_class_id
        self._screen_class_ids = screen_ids

    @property
    def qr_backend(self) -> str:
        return self.qr_stage.backend

    # ------------------------------------------------------------------ lifecycle

    def load_model(self) -> None:
        """Load a local model asset. Downloads belong to setup, outside live capture."""
        model_path = Path(self.model_path)
        if model_path.suffix.lower() == ".pt":
            raise ValueError(
                f"Runtime chỉ chạy ONNX. Xuất checkpoint {model_path.name} bằng "
                "scripts/export_onnx_model.py rồi trỏ model.optimized_path tới bản .onnx."
            )
        if not model_path.is_file() or model_path.suffix.lower() != ".onnx":
            raise FileNotFoundError(f"Cần mô hình .onnx có sẵn trên máy: {model_path}")

        logger.info("Detector: loading ONNX model from %s", self.model_path)
        if self.manifest is not None:
            self.manifest.validate_asset(model_path)
        self._bind_model(OnnxYolo(model_path, self.image_size, self.cpu_threads, self.device))
        if self.manifest is not None:
            ordered = sorted(self._name_to_id, key=self._name_to_id.__getitem__)
            self.manifest.validate_learned_classes(ordered)
            runtime_names = set(self._name_to_id) | set(HYBRID_PRIVACY_CLASSES)
            if self.phone_model is not None:
                runtime_names.add("cell phone")
            self.manifest.validate_runtime_classes(runtime_names)
        logger.info("Detector: model loaded")

    def _bind_model(self, model: Any) -> None:
        self.model = model
        names = model.names
        if isinstance(names, dict):
            self._name_to_id = {str(v): int(k) for k, v in names.items()}
        else:
            self._name_to_id = {str(v): int(i) for i, v in enumerate(names)}

    def reset_caches(self) -> None:
        """Clear stateful frame/ROI caches across rule, flip, or session resets."""
        self.scene.reset()
        self.verifier.reset()
        self.qr_stage.reset()
        self.documents.reset()

    # ---------------------------------------------------------------- capabilities

    @property
    def supported_class_names(self) -> set[str]:
        """Return the exact class names actively detectable by the configured pipeline."""
        if self.model is None:
            return set()
        phone_classes = {"cell phone"} if self.phone_model is not None else set()
        disabled_primary = {
            str(cls) for cls, thr in self.learned_confidence.items() if thr >= 1.0
        } - set(HYBRID_PRIVACY_CLASSES)
        if self.manifest is not None:
            return (set(self.manifest.supported_privacy_classes) - disabled_primary) | phone_classes
        names = self.model.names
        values = names.values() if isinstance(names, dict) else names
        extra = {"qr_code"} | (set(TEXT_VERIFIED_CLASSES) if self.text_detector else set())
        return ({str(name) for name in values} - disabled_primary) | extra | phone_classes

    @property
    def experimental_class_names(self) -> set[str]:
        """Identify classes that remain unimplemented / experimental."""
        return self.supported_class_names & EXPERIMENTAL_CLASSES

    # ------------------------------------------------------------------- inference

    def detect(
        self,
        frame: np.ndarray | None,
        selected_classes: Collection[str] | None = None,
        *,
        use_heuristics: bool = True,
        excluded_zones: Sequence[BBox] | None = None,
    ) -> list[Detection]:
        if self.model is None or frame is None or getattr(frame, "size", 0) == 0:
            return []
        excluded = tuple(excluded_zones) if excluded_zones is not None else ()
        learned_conf = self.learned_confidence
        has_dedicated_phone = self.phone_model is not None and learned_conf.get("cell phone", 0) >= 1.0
        phone_unselected = selected_classes is not None and "cell phone" not in selected_classes

        yolo_classes: list[int] | None = None
        all_non_phone_ids: list[int] | None = None
        run_yolo = True
        if self._name_to_id:
            requested = (
                set(self._name_to_id) if selected_classes is None
                else set(selected_classes) & set(self._name_to_id)
            )
            if has_dedicated_phone:
                requested.discard("cell phone")
            yolo_classes = sorted(self._name_to_id[name] for name in requested)
            run_yolo = bool(yolo_classes)
            all_non_phone_ids = sorted(
                idx for name, idx in self._name_to_id.items() if learned_conf.get(name, 0.0) < 1.0
            )

        raw: list[dict[str, Any]] = []
        if run_yolo:
            # OnnxYolo scores every active class so unselected proposals can suppress duplicates,
            # while respecting learned_confidence >= 1.0 (disabled noisy primary classes).
            ids = all_non_phone_ids if isinstance(self.model, OnnxYolo) else yolo_classes
            raw = self.model.detect(frame, ids, self.confidence, self.iou)

        height, width = frame.shape[:2]
        frame_area = float(max(1, height * width))
        sem_tuning = self.tuning.semantic
        vetoed_boxes: list[BBox] = []
        verified = self.verifier.filter(
            frame,
            raw,
            text_detector=self.text_detector,
            base_confidence=self.confidence,
            use_cache=True,
            vetoed_boxes=vetoed_boxes,
        )
        keep_conf = sem_tuning.unselected_suppression_confidence
        phone_conf = sem_tuning.unselected_phone_confidence
        unselected_phone_boxes: list[BBox] = (
            [d["bbox"] for d in verified if d["class_name"] == "cell phone" and float(d["confidence"]) >= phone_conf]
            if phone_unselected else []
        )
        semantic_boxes = [
            *vetoed_boxes,
            *(
                d["bbox"] for d in verified
                if selected_classes is None or d["class_name"] in selected_classes or float(d["confidence"]) >= keep_conf
            ),
        ]
        detections = suppress_dominated_by_unselected(
            verified,
            selected_classes,
            min_winner_confidence=keep_conf,
            min_margin=sem_tuning.unselected_dominance_margin,
            min_iou=sem_tuning.cross_class_iou,
        )

        if learned_conf:
            minimum_area = frame_area * self.learned_confidence_min_box_fraction
            detections = [
                d for d in detections
                if ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]) < minimum_area)
                or d["confidence"] >= learned_conf.get(d["class_name"], 0)
            ]

        if self.phone_model is not None and (selected_classes is None or "cell phone" in selected_classes):
            detections.extend(self.phone_model.detect(frame, [self._phone_class_id], self.confidence, self.iou))

        if use_heuristics:
            for extra in self._detect_qr_and_cards(
                frame, selected_classes, excluded_zones=excluded, existing=detections, semantic_boxes=semantic_boxes,
            ):
                if float(extra["confidence"]) < self.confidence:
                    continue
                extra.setdefault("source", "heuristic")
                detections.append(extra)

        if any(d["class_name"] in TEXT_VERIFIED_CLASSES for d in detections):
            screen_boxes: list[BBox] = []
            if self.phone_model is not None and np.any(frame):
                query_ids: list[int] = []
                if phone_unselected:
                    query_ids.append(self._phone_class_id)
                query_ids.extend(self._screen_class_ids)
                if query_ids:
                    query_floor = (
                        min(phone_conf, sem_tuning.unselected_screen_confidence)
                        if phone_unselected else sem_tuning.unselected_screen_confidence
                    )
                    ref_hits = self.phone_model.detect(frame, query_ids, query_floor, self.iou)
                    if phone_unselected:
                        unselected_phone_boxes.extend(
                            d["bbox"] for d in ref_hits
                            if d["class_name"] == "cell phone" and float(d["confidence"]) >= phone_conf
                        )
                    screen_boxes.extend(
                        d["bbox"] for d in ref_hits
                        if d["class_name"] in {"tv", "laptop"}
                        and float(d["confidence"]) >= sem_tuning.unselected_screen_confidence
                    )
            if unselected_phone_boxes or screen_boxes:
                detections = [
                    d for d in detections
                    if d["class_name"] not in TEXT_VERIFIED_CLASSES
                    or (
                        not _overlaps_unselected_phone(
                            d,
                            unselected_phone_boxes,
                            min_iou=sem_tuning.unselected_phone_iou,
                            min_cover_ratio=sem_tuning.unselected_phone_cover_ratio,
                            min_area_ratio=sem_tuning.unselected_phone_min_area_ratio,
                        )
                        and not _overlaps_electronic_screen(
                            d,
                            screen_boxes,
                            min_iou=sem_tuning.unselected_screen_iou,
                        )
                    )
                ]

        return cast(list[Detection], detections)

    def _detect_qr_and_cards(
        self,
        frame: np.ndarray,
        selected_classes: Collection[str] | None = None,
        *,
        excluded_zones: Sequence[BBox] = (),
        existing: Sequence[dict[str, Any]] = (),
        semantic_boxes: Sequence[BBox] = (),
    ) -> list[dict[str, Any]]:
        """Run the heuristic stages (QR, then document recovery) on a valid BGR frame."""
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return []
        h, w = frame.shape[:2]
        if h < 40 or w < 40 or not np.any(frame):
            return []
        qr_changed, doc_changed = self.scene.update(frame)

        extra: list[dict[str, Any]] = []
        if selected_classes is None or "qr_code" in selected_classes:
            extra.extend(self.qr_stage.detect(frame, scene_changed=qr_changed))

        primary = None
        if isinstance(self.model, OnnxYolo):
            primary = PrimaryModel(self.model, self._name_to_id, self.learned_confidence, self.confidence, self.iou)
        extra.extend(self.documents.detect(
            frame, selected_classes, text_detector=self.text_detector, primary=primary,
            excluded_zones=excluded_zones, known=[*existing, *extra], semantic_boxes=semantic_boxes,
            scene_changed=doc_changed, active_changed=self.scene.active_changed,
        ))
        return extra

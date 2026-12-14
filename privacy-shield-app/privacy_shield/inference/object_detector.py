"""Semantic AI object, card, document, and QR detector (YOLOv8 + DBNet + ZXing-C++)."""

from __future__ import annotations

import os
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from privacy_shield.inference.model_bundle import ModelManifest
from privacy_shield.inference.onnx_text_detector import (
    OnnxTextDetector,
    RoiTextLayout,
    TextOrientationCandidate,
)
from privacy_shield.inference.onnx_yolo import OnnxYolo
from privacy_shield.inference.qr_regions import find_qr_regions
from privacy_shield.logging_config import get_logger
from privacy_shield.privacy.temporal_smoothing import calculate_iou

logger = get_logger(__name__)

TEXT_VERIFIED_CLASSES: frozenset[str] = frozenset({
    "id_card",
    "credit_card",
    "receipt",
    "document",
})
HYBRID_PRIVACY_CLASSES: frozenset[str] = TEXT_VERIFIED_CLASSES | frozenset({"qr_code"})
EXPERIMENTAL_CLASSES: frozenset[str] = frozenset({"smartphone_screen"})
_CLOSEUP_PRIORITY: tuple[str, ...] = ("document", "receipt", "id_card", "credit_card")
_DARK_CARD_LUT: np.ndarray = np.array(
    [min(255, round(((idx / 255.0) ** 0.48) * 255.0)) for idx in range(256)],
    dtype=np.uint8,
)


class Detector:
    model_path: str
    confidence: float
    iou: float
    device: str
    image_size: int
    manifest: ModelManifest | None
    model: Any
    _qr_detector: cv2.QRCodeDetector | None
    qr_backend: str = "zxing"
    phone_model: OnnxYolo | None = None
    text_detector: OnnxTextDetector | None = None
    learned_confidence: Mapping[str, float] | None = None
    learned_confidence_min_box_fraction: float = 0.0

    def __init__(
        self,
        model_path: str | Path = "models/yolov8n.pt",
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
    ) -> None:
        self.model_path = str(model_path)
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.image_size = image_size
        self.cpu_threads = cpu_threads
        self.qr_backend = qr_backend
        self.engine = "ultralytics"
        self.manifest = ModelManifest.load(manifest_path) if manifest_path else None
        self.model = None
        self._qr_detector = cv2.QRCodeDetector()
        self.phone_model = phone_model
        self.text_detector = text_detector
        self.learned_confidence = dict(learned_confidence or {})
        self.learned_confidence_min_box_fraction = learned_confidence_min_box_fraction
        self._roi_text_cache: dict[tuple[int, int, int, int, int], RoiTextLayout] = {}
        self._last_thumb: np.ndarray | None = None
        self._closeup_tick: int = 0
        self._cached_closeup: list[tuple[int, int, int, int]] = []
        self._cached_canonical_docs: list[dict[str, Any]] = []
        self._prev_known_doc_count: int = 0
        self._prev_excluded_zones: tuple[tuple[int, int, int, int], ...] = ()
        if phone_model is not None:
            phone_ids = [index for index, name in phone_model.names.items() if name == "cell phone"]
            if len(phone_ids) != 1:
                raise ValueError("The reference model must contain exactly one cell phone class")
            self._phone_class_id = phone_ids[0]
        self.load_model()

    @property
    def supported_class_names(self) -> set[str]:
        """Return the exact class names actively detectable by the configured pipeline."""
        if self.model is None:
            return set()
        phone_classes = {"cell phone"} if getattr(self, "phone_model", None) is not None else set()
        learned_conf = getattr(self, "learned_confidence", None) or {}
        disabled_primary = {str(cls) for cls, thr in learned_conf.items() if thr >= 1.0} - set(HYBRID_PRIVACY_CLASSES)
        if self.manifest is not None:
            return (set(self.manifest.supported_privacy_classes) - disabled_primary) | phone_classes
        names = self.model.names
        values = names.values() if isinstance(names, dict) else names
        extra = {"qr_code"} | (set(TEXT_VERIFIED_CLASSES) if getattr(self, "text_detector", None) else set())
        return ({str(name) for name in values} - disabled_primary) | extra | phone_classes

    def load_model(self) -> None:
        """Load a local model asset. Downloads belong to setup, outside live capture."""
        model_path = Path(self.model_path)
        if not model_path.is_file() or model_path.suffix.lower() not in {".pt", ".onnx"}:
            raise FileNotFoundError(f"Cần mô hình .pt hoặc .onnx có sẵn trên máy: {model_path}")

        logger.info("Detector: loading YOLO model from %s", self.model_path)
        if self.manifest is not None:
            self.manifest.validate_asset(model_path)
        if model_path.suffix.lower() == ".onnx":
            self.model = OnnxYolo(model_path, self.image_size, self.cpu_threads, self.device)
            self.engine = "onnxruntime"
        else:
            os.environ["YOLO_OFFLINE"] = "true"
            os.environ["YOLO_AUTOINSTALL"] = "false"
            from ultralytics import YOLO

            self.model = YOLO(self.model_path)
        names = self.model.names
        if isinstance(names, dict):
            self._name_to_id: dict[str, int] = {str(v): int(k) for k, v in names.items()}
            runtime_names = {str(v) for v in names.values()}
        else:
            self._name_to_id = {str(v): int(i) for i, v in enumerate(names)}
            runtime_names = {str(v) for v in names}
        if self.manifest is not None:
            ordered_names = sorted(self._name_to_id, key=lambda name: self._name_to_id[name])
            self.manifest.validate_learned_classes(ordered_names)
            runtime_names |= set(HYBRID_PRIVACY_CLASSES)
            if self.phone_model is not None:
                runtime_names.add("cell phone")
            self.manifest.validate_runtime_classes(runtime_names)
        logger.info("Detector: model loaded")

    @property
    def experimental_class_names(self) -> set[str]:
        """Identify classes that remain unimplemented / experimental."""
        return self.supported_class_names & EXPERIMENTAL_CLASSES

    def reset_caches(self) -> None:
        """Clear stateful frame/ROI caches across rule, flip, or session resets."""
        self._last_thumb = None
        self._roi_text_cache = {}
        self._cached_closeup = []
        self._cached_canonical_docs = []
        self._cached_qr_boxes: list[tuple[int, int, int, int]] | None = None
        self._qr_tick = 0
        self._closeup_tick = 0
        self._prev_known_doc_count = 0
        self._prev_excluded_zones = ()

    def _scene_changed(self, frame: np.ndarray) -> tuple[bool, bool]:
        thumb = cv2.resize(frame[:, :, 1], (16, 9), interpolation=cv2.INTER_AREA).astype(np.int16)
        prev = getattr(self, "_last_thumb", None)
        self._last_thumb = thumb
        if prev is None or prev.shape != thumb.shape:
            return True, True
        delta = np.abs(thumb - prev)
        mean_d = float(np.mean(delta))
        max_d = float(np.max(delta))
        return (mean_d > 2.5 or max_d > 10.0), (mean_d > 5.5 or max_d > 16.0)

    def _analyze_roi_cached(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> RoiTextLayout | None:
        text_det = getattr(self, "text_detector", None)
        if text_det is None:
            return None
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, bbox[0]), max(0, bbox[1])
        x2, y2 = min(fw, bbox[2]), min(fh, bbox[3])
        if x2 <= x1 or y2 <= y1:
            return RoiTextLayout(False, False, 0, 1.0, 0.0)
        sub = frame[y1:y2:2, x1:x2:2]
        digest = int(sub.sum()) ^ (int(sub.std() * 100) << 16)
        key = (x1, y1, x2, y2, digest)
        cache: dict[tuple[int, int, int, int, int], RoiTextLayout] = getattr(self, "_roi_text_cache", {})
        if key in cache:
            return cache[key]

        clipped = (x1, y1, x2, y2)
        layout: RoiTextLayout
        if hasattr(text_det, "analyze_roi"):
            layout = text_det.analyze_roi(frame, clipped)
        else:
            has_t = bool(text_det.has_printed_text(frame, clipped))
            layout = RoiTextLayout(has_t, has_t, 1 if has_t else 0, 0.1 if has_t else 1.0, 0.9 if has_t else 0.0)
        if len(cache) >= 32:
            cache.clear()
        cache[key] = layout
        self._roi_text_cache = cache
        return layout

    def detect(
        self,
        frame: np.ndarray | None,
        selected_classes: Collection[str] | None = None,
        *,
        use_heuristics: bool = True,
        excluded_zones: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Detect sensitive objects via Semantic YOLOv8 + DBNet Text Fusion + ZXing QR."""
        if self.model is None or frame is None or getattr(frame, "size", 0) == 0:
            return []
        if excluded_zones is None:
            excluded_zones = getattr(self, "_active_excluded_zones", ())

        name_to_id = getattr(self, "_name_to_id", None)
        learned_conf = getattr(self, "learned_confidence", None) or {}
        has_dedicated_phone = getattr(self, "phone_model", None) is not None and learned_conf.get("cell phone", 0) >= 1.0
        yolo_classes: list[int] | None = None
        all_non_phone_ids: list[int] | None = None
        run_yolo = True
        if name_to_id:
            requested = set(name_to_id) if selected_classes is None else (set(selected_classes) & set(name_to_id))
            if has_dedicated_phone:
                requested.discard("cell phone")
            yolo_classes = sorted(name_to_id[name] for name in requested)
            run_yolo = bool(yolo_classes)
            all_non_phone_ids = sorted(
                idx for name, idx in name_to_id.items() if learned_conf.get(name, 0.0) < 1.0
            )

        query_conf = self.confidence

        raw_detections: list[dict[str, Any]] = []
        if run_yolo and isinstance(self.model, OnnxYolo):
            raw_detections = self.model.detect(frame, all_non_phone_ids, query_conf, self.iou)
        elif run_yolo and hasattr(self.model, "detect"):
            raw_detections = self.model.detect(frame, yolo_classes, query_conf, self.iou)
        elif run_yolo:
            predict_kwargs: dict[str, Any] = {
                "source": frame,
                "conf": query_conf,
                "iou": self.iou,
                "device": self.device,
                "verbose": False,
                "imgsz": self.image_size,
            }
            if yolo_classes:
                predict_kwargs["classes"] = yolo_classes

            results = self.model.predict(**predict_kwargs)
            if len(results) > 0:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0].item())
                    class_name = str(self.model.names[cls_id])
                    if selected_classes is not None and class_name not in selected_classes:
                        continue
                    confidence = float(box.conf[0].item())
                    xyxy = box.xyxy[0].cpu().numpy().reshape(-1)
                    x1, y1, x2, y2 = map(int, xyxy[:4])
                    raw_detections.append({
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": (x1, y1, x2, y2),
                    })

        height, width = frame.shape[:2]
        frame_area = float(max(1, height * width))
        all_verified_semantic = self._filter_semantic_detections(frame, raw_detections, use_cache=True)
        all_semantic_boxes = [
            d["bbox"]
            for d in all_verified_semantic
            if (selected_classes is None or d["class_name"] in selected_classes) or float(d["confidence"]) >= 0.72
        ]
        detections = [
            d
            for d in all_verified_semantic
            if selected_classes is None or d["class_name"] in selected_classes
        ]

        if learned_conf:
            min_frac = getattr(self, "learned_confidence_min_box_fraction", 0.0)
            minimum_area = frame_area * min_frac
            detections = [
                d
                for d in detections
                if ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]) < minimum_area)
                or d["confidence"] >= learned_conf.get(d["class_name"], 0)
            ]

        phone_model = getattr(self, "phone_model", None)
        if phone_model is not None and (selected_classes is None or "cell phone" in selected_classes):
            detections.extend(phone_model.detect(frame, [self._phone_class_id], self.confidence, self.iou))

        if use_heuristics:
            for qr_det in self._detect_qr_and_cards(
                frame,
                selected_classes,
                excluded_zones=excluded_zones,
                existing=detections,
                semantic_boxes=all_semantic_boxes,
            ):
                qr_det.setdefault("source", "heuristic")
                detections.append(qr_det)

        return detections

    def _detect_qr_and_cards(
        self,
        frame: np.ndarray,
        selected_classes: Collection[str] | None = None,
        *,
        excluded_zones: Sequence[tuple[int, int, int, int]] = (),
        existing: Sequence[dict[str, Any]] = (),
        semantic_boxes: Sequence[tuple[int, int, int, int]] = (),
    ) -> list[dict[str, Any]]:
        """Detect QR codes (ZXing-C++ / OpenCV) and close-up overflowing DBNet text sheets."""
        extra: list[dict[str, Any]] = []
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return extra
        h, w = frame.shape[:2]
        if h < 40 or w < 40 or not np.any(frame):
            return extra

        def want(cls_name: str) -> bool:
            return selected_classes is None or cls_name in selected_classes

        qr_changed, doc_changed = self._scene_changed(frame)

        if want("qr_code"):
            qr_backend = getattr(self, "qr_backend", "zxing")
            if qr_backend == "zxing":
                qr_tick = getattr(self, "_qr_tick", 0)
                cached_qrs = getattr(self, "_cached_qr_boxes", None)
                if cached_qrs == [] and not qr_changed and qr_tick % 45 != 0:
                    qr_boxes = []
                else:
                    qr_boxes = find_qr_regions(frame)
                    self._cached_qr_boxes = qr_boxes
                self._qr_tick = qr_tick + 1
                extra.extend(
                    {"class_name": "qr_code", "confidence": 0.96, "bbox": box, "source": "heuristic"}
                    for box in qr_boxes
                )
            elif qr_backend == "opencv":
                max_dim = max(w, h)
                scale = 320.0 / float(max_dim) if max_dim > 320 else 1.0
                sw, sh = max(40, round(w * scale)), max(40, round(h * scale))
                small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else frame
                small_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                qr_det = getattr(self, "_qr_detector", None) or cv2.QRCodeDetector()
                self._qr_detector = qr_det
                found, symbols = qr_det.detectMulti(small_gray)
                if not found or symbols is None:
                    found, points = qr_det.detect(small_gray)
                    symbols = (points,) if found and points is not None else ()
                inv_x, inv_y = w / sw, h / sh
                for points in symbols:
                    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
                    qx1, qy1 = int(np.clip(pts[:, 0].min(), 0, sw - 1)), int(np.clip(pts[:, 1].min(), 0, sh - 1))
                    qx2, qy2 = int(np.clip(pts[:, 0].max(), 0, sw - 1)), int(np.clip(pts[:, 1].max(), 0, sh - 1))
                    qw, qh = qx2 - qx1, qy2 - qy1
                    if qw >= 16 and qh >= 16 and 0.55 <= qw / qh <= 1.80 and qw * qh < sw * sh * 0.30:
                        roi = small_gray[qy1:qy2, qx1:qx2]
                        if roi.size > 0 and float(np.std(roi)) >= 28.0:
                            extra.append({
                                "class_name": "qr_code",
                                "confidence": 0.96,
                                "bbox": (
                                    int(np.clip(qx1 * inv_x, 0, w - 1)),
                                    int(np.clip(qy1 * inv_y, 0, h - 1)),
                                    int(np.clip(qx2 * inv_x, 0, w - 1)),
                                    int(np.clip(qy2 * inv_y, 0, h - 1)),
                                ),
                                "source": "heuristic",
                            })

        # Neural DBNet fallback for close-up overflowing documents and rotated/dark cards & sheets
        text_det = getattr(self, "text_detector", None)
        active_doc_classes = [c for c in _CLOSEUP_PRIORITY if want(c)]
        if text_det is not None and active_doc_classes:
            all_known = list(existing) + extra
            known_bboxes = list({*semantic_boxes, *(d["bbox"] for d in all_known)})
            known_doc_count = len(known_bboxes)
            zones_key = tuple((int(z[0]), int(z[1]), int(z[2]), int(z[3])) for z in excluded_zones)
            rules_key = tuple(active_doc_classes)
            scene_changed = doc_changed
            tick = getattr(self, "_closeup_tick", 0)
            prev_doc_count = getattr(self, "_prev_known_doc_count", 0)
            prev_zones = getattr(self, "_prev_excluded_zones", ())
            prev_rules = getattr(self, "_prev_active_doc_rules", ())
            if (
                scene_changed
                or tick % 45 == 0
                or known_doc_count < prev_doc_count
                or zones_key != prev_zones
                or rules_key != prev_rules
            ):
                orients: list[TextOrientationCandidate] = []
                if hasattr(text_det, "analyze_scene_text"):
                    clusters, orients = text_det.analyze_scene_text(
                        frame,
                        excluded_zones=excluded_zones,
                        known_boxes=known_bboxes,
                    )
                else:
                    clusters = text_det.detect_closeup_text_documents(
                        frame,
                        excluded_zones=excluded_zones,
                        known_boxes=known_bboxes,
                    )
                canonical_docs: list[dict[str, Any]] = []
                if orients and isinstance(self.model, OnnxYolo):
                    running_known = list(known_bboxes)
                    for cand_orient in orients:
                        found_docs = self._recover_canonical_documents(
                            frame, cand_orient, active_doc_classes, excluded_zones, running_known
                        )
                        for fdoc in found_docs:
                            canonical_docs.append(fdoc)
                            running_known.append(fdoc["bbox"])
                self._cached_closeup = clusters
                self._cached_canonical_docs = canonical_docs
            else:
                clusters = getattr(self, "_cached_closeup", [])
                canonical_docs = getattr(self, "_cached_canonical_docs", [])
            self._closeup_tick = tick + 1
            self._prev_known_doc_count = known_doc_count
            self._prev_excluded_zones = zones_key
            self._prev_active_doc_rules = rules_key

            for cand_det in canonical_docs:
                cbox = cand_det["bbox"]
                if not any(calculate_iou(cbox, k["bbox"]) >= 0.30 for k in all_known):
                    extra.append(dict(cand_det))
                    all_known.append(cand_det)

            assigned_cls = active_doc_classes[0]
            for cbox in clusters:
                cx1, cy1, cx2, cy2 = cbox
                c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
                covered = False
                for known in all_known:
                    kx1, ky1, kx2, ky2 = known["bbox"]
                    ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
                    ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    if inter / c_area >= 0.45 or calculate_iou(cbox, known["bbox"]) >= 0.30:
                        covered = True
                        break
                if not covered:
                    extra.append({
                        "class_name": assigned_cls,
                        "confidence": 0.82,
                        "bbox": cbox,
                        "source": "text_cluster",
                    })

        return extra

    def _filter_semantic_detections(
        self,
        source_frame: np.ndarray,
        raw_detections: Sequence[dict[str, Any]],
        *,
        use_cache: bool,
        raw_dark_frame: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        height, width = source_frame.shape[:2]
        frame_area = float(max(1, height * width))
        text_det = getattr(self, "text_detector", None)
        dark_ref = raw_dark_frame if raw_dark_frame is not None else source_frame
        accepted: list[dict[str, Any]] = []

        for det in raw_detections:
            cls_name = det["class_name"]
            conf = float(det["confidence"])
            x1, y1, x2, y2 = det["bbox"]
            box_area = float(max(0, x2 - x1) * max(0, y2 - y1))

            if cls_name in TEXT_VERIFIED_CLASSES and text_det is not None:
                if (box_area > frame_area * 0.65 and conf < 0.55) or (box_area > frame_area * 0.92 and conf < 0.70):
                    continue
                floor_large = min(0.45, self.confidence + 0.20)
                floor_norm = min(0.34, self.confidence + 0.09)
                min_semantic_conf = max(self.confidence, floor_large if box_area > frame_area * 0.12 else floor_norm)
                if conf < min_semantic_conf:
                    continue

                if use_cache:
                    layout = self._analyze_roi_cached(source_frame, (x1, y1, x2, y2))
                elif hasattr(text_det, "analyze_roi"):
                    layout = text_det.analyze_roi(source_frame, (x1, y1, x2, y2))
                else:
                    has_t = bool(text_det.has_printed_text(source_frame, (x1, y1, x2, y2)))
                    layout = RoiTextLayout(has_t, has_t, 1 if has_t else 0, 0.1 if has_t else 1.0, 0.9 if has_t else 0.0)
                if layout is None:
                    continue
                motion_relaxed = conf >= max(0.74, self.confidence) and box_area <= frame_area * 0.35
                if not (layout.has_blurred_text if motion_relaxed else layout.has_clear_text):
                    continue

                if cls_name in {"id_card", "credit_card"}:
                    bw_cand, bh_cand = max(1, x2 - x1), max(1, y2 - y1)
                    # Invariant A: ID-1 cards are never dark square multi-row wall menu boards
                    if (
                        box_area > frame_area * 0.05
                        and 0.78 <= (bw_cand / bh_cand) <= 1.25
                        and layout.horizontal_rows >= 5
                    ):
                        roi_patch = dark_ref[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]
                        if roi_patch.size > 0 and float(np.median(roi_patch)) < 80.0:
                            continue
                    # Invariant B: Large vertical slabs (>10% frame) must carry text across both halves
                    if box_area > frame_area * 0.10 and bh_cand > bw_cand * 1.05 and not layout.spans_card_body:
                        continue
                elif cls_name in {"document", "receipt"}:
                    doc_patch = dark_ref[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]
                    if doc_patch.size > 0:
                        doc_hsv = cv2.cvtColor(doc_patch, cv2.COLOR_BGR2HSV)
                        if float(np.median(doc_hsv[:, :, 1])) > 75.0:
                            continue
            elif conf < self.confidence:
                continue

            accepted.append(det)
        return accepted

    def _recover_canonical_documents(
        self,
        frame: np.ndarray,
        orient: TextOrientationCandidate,
        active_doc_classes: Sequence[str],
        excluded_zones: Sequence[tuple[int, int, int, int]],
        known_boxes: Sequence[tuple[int, int, int, int]] = (),
    ) -> list[dict[str, Any]]:
        name_to_id = getattr(self, "_name_to_id", None) or {}
        active_doc_set = {c for c in active_doc_classes if c in name_to_id}
        if not active_doc_set:
            return []
        learned_conf = getattr(self, "learned_confidence", None) or {}
        all_yolo_ids = sorted(
            idx for name, idx in name_to_id.items() if learned_conf.get(name, 0.0) < 1.0
        )

        fh, fw = frame.shape[:2]
        frame_area = float(max(1, fh * fw))
        scale = min(1.0, 640.0 / max(fw, fh))
        sw, sh = max(64, round(fw * scale)), max(64, round(fh * scale))
        small_raw = (
            cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else (frame.copy() if known_boxes else frame)
        )
        if known_boxes:
            if small_raw is frame:
                small_raw = small_raw.copy()
            fill_val = int(np.median(small_raw))
            for kx1, ky1, kx2, ky2 in known_boxes:
                sx1, sy1 = max(0, int(kx1 * scale)), max(0, int(ky1 * scale))
                sx2, sy2 = min(sw, int(np.ceil(kx2 * scale))), min(sh, int(np.ceil(ky2 * scale)))
                small_raw[sy1:sy2, sx1:sx2] = fill_val

        small_src = cv2.LUT(small_raw, _DARK_CARD_LUT) if orient.is_dark_surface else small_raw
        inv_sx, inv_sy = fw / sw, fh / sh
        tcx, tcy = orient.cx * scale, orient.cy * scale

        phi = orient.angle_deg
        candidate_angles: list[float] = []
        if orient.is_dark_surface:
            candidate_angles.append(0.0)
        for raw_ang in (phi, phi + 180.0):
            ang_mod = raw_ang % 360.0
            if not orient.is_dark_surface and min(ang_mod, 360.0 - ang_mod) <= 14.0:
                continue
            if all(min(abs(ang_mod - prev), 360.0 - abs(ang_mod - prev)) > 18.0 for prev in candidate_angles):
                candidate_angles.append(ang_mod)

        for ang in candidate_angles:
            if ang == 0.0:
                rot_src = small_src
                rot_dark = small_raw
                inv_mat = None
            else:
                mat = cv2.getRotationMatrix2D((tcx, tcy), ang, 1.0)
                mat[0, 2] += sw / 2.0 - tcx
                mat[1, 2] += sh / 2.0 - tcy
                rot_src = cv2.warpAffine(
                    small_src, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )
                rot_dark = (
                    cv2.warpAffine(small_raw, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    if orient.is_dark_surface
                    else rot_src
                )
                inv_mat = cv2.invertAffineTransform(mat)

            raw_hits = self.model.detect(rot_src, all_yolo_ids, self.confidence, self.iou)
            verified = self._filter_semantic_detections(
                rot_src, raw_hits, use_cache=False, raw_dark_frame=rot_dark
            )
            recovered: list[dict[str, Any]] = []
            for hit in verified:
                if hit["class_name"] not in active_doc_set:
                    continue
                if not orient.is_dark_surface and abs(phi) <= 14.0 and float(hit["confidence"]) < max(0.58, self.confidence):
                    continue
                x1, y1, x2, y2 = hit["bbox"]
                if inv_mat is not None:
                    corners = np.array([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], dtype=np.float32)
                    mapped = cv2.transform(corners, inv_mat)[0]
                    fx1 = max(0, int(np.floor(mapped[:, 0].min() * inv_sx)))
                    fy1 = max(0, int(np.floor(mapped[:, 1].min() * inv_sy)))
                    fx2 = min(fw, int(np.ceil(mapped[:, 0].max() * inv_sx)))
                    fy2 = min(fh, int(np.ceil(mapped[:, 1].max() * inv_sy)))
                else:
                    fx1 = max(0, int(np.floor(x1 * inv_sx)))
                    fy1 = max(0, int(np.floor(y1 * inv_sy)))
                    fx2 = min(fw, int(np.ceil(x2 * inv_sx)))
                    fy2 = min(fh, int(np.ceil(y2 * inv_sy)))
                if fx2 <= fx1 or fy2 <= fy1:
                    continue
                if orient.is_dark_surface and (fx2 - fx1) * (fy2 - fy1) > frame_area * 0.16:
                    continue
                ccx, ccy = (fx1 + fx2) // 2, (fy1 + fy2) // 2
                if any(ex1 <= ccx <= ex2 and ey1 <= ccy <= ey2 for ex1, ey1, ex2, ey2 in excluded_zones):
                    roi_hsv = cv2.cvtColor(frame[fy1:fy2, fx1:fx2], cv2.COLOR_BGR2HSV)
                    if not (float(np.median(roi_hsv[:, :, 2])) >= 160.0 and float(np.median(roi_hsv[:, :, 1])) <= 50.0):
                        continue
                recovered.append({
                    "class_name": hit["class_name"],
                    "confidence": float(hit["confidence"]),
                    "bbox": (fx1, fy1, fx2, fy2),
                    "source": "heuristic",
                })
            if recovered:
                return recovered
        return []

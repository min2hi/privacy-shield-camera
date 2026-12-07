from __future__ import annotations

import os
from collections.abc import Collection, Iterator, Mapping
from itertools import chain
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from privacy_shield.inference.model_bundle import ModelManifest
from privacy_shield.inference.onnx_yolo import OnnxYolo
from privacy_shield.inference.qr_regions import find_qr_regions
from privacy_shield.logging_config import get_logger

logger = get_logger(__name__)

HYBRID_PRIVACY_CLASSES: frozenset[str] = frozenset({
    "id_card",
    "credit_card",
    "qr_code",
    "receipt",
    "document",
})
EXPERIMENTAL_CLASSES = frozenset({"id_card", "credit_card", "receipt", "document", "smartphone_screen"})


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
    learned_confidence: Mapping[str, float] | None = None
    learned_confidence_min_box_fraction: float = 0.0

    def __init__(
        self,
        model_path: str | Path = "models/yolov8n.pt",
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        image_size: int = 640,
        manifest_path: str | Path | None = None,
        cpu_threads: int = 2,
        qr_backend: str = "zxing",
        phone_model: OnnxYolo | None = None,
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
        self.learned_confidence = dict(learned_confidence or {})
        self.learned_confidence_min_box_fraction = learned_confidence_min_box_fraction
        if phone_model is not None:
            phone_ids = [index for index, name in phone_model.names.items() if name == "cell phone"]
            if len(phone_ids) != 1:
                raise ValueError("The reference model must contain exactly one cell phone class")
            self._phone_class_id = phone_ids[0]
        self.load_model()

    @property
    def supported_class_names(self) -> set[str]:
        """Return the exact class names exposed by the loaded model + hybrid CV pipeline."""
        if self.model is None:
            return set()
        phone_classes = {"cell phone"} if self.phone_model is not None else set()
        if self.manifest is not None:
            return set(self.manifest.supported_privacy_classes) | phone_classes
        names = self.model.names
        values = names.values() if isinstance(names, dict) else names
        return {str(name) for name in values} | set(HYBRID_PRIVACY_CLASSES) | phone_classes

    def load_model(self) -> None:
        """Load a local model asset. Downloads belong to setup, outside live capture."""
        model_path = Path(self.model_path)
        if not model_path.is_file() or model_path.suffix.lower() not in {".pt", ".onnx"}:
            raise FileNotFoundError(f"Cần mô hình .pt hoặc .onnx có sẵn trên máy: {model_path}")

        logger.info("Detector: loading YOLO model from %s", self.model_path)
        if self.manifest is not None:
            self.manifest.validate_asset(self.model_path)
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
            self.manifest.validate_learned_classes(sorted(self._name_to_id, key=self._name_to_id.get))
            runtime_names |= set(HYBRID_PRIVACY_CLASSES)
            if self.phone_model is not None:
                runtime_names.add("cell phone")
            self.manifest.validate_runtime_classes(runtime_names)
        logger.info("Detector: model loaded")

    @property
    def experimental_class_names(self) -> set[str]:
        """Identify classes currently backed only by heuristics or the dev bundle."""
        if self.manifest is None or self.manifest.status != "validated":
            return self.supported_class_names & EXPERIMENTAL_CLASSES
        return (self.supported_class_names - self._name_to_id.keys()) & EXPERIMENTAL_CLASSES

    def detect(
        self, frame: np.ndarray | None, selected_classes: Collection[str] | None = None,
        *, use_heuristics: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Chạy phát hiện đối tượng trên một frame ảnh (kết hợp YOLOv8 + OpenCV QR/Card/Document).
        selected_classes: Danh sách tên các class cần lọc. Nếu None, nhận diện tất cả các class.
        Trả về: Danh sách các dict [{ 'class_name': ..., 'confidence': ..., 'bbox': (x1, y1, x2, y2) }]
        """
        if self.model is None or frame is None or getattr(frame, "size", 0) == 0:
            return []

        name_to_id = getattr(self, "_name_to_id", None)
        yolo_classes: list[int] | None = None
        run_yolo = True
        if name_to_id and selected_classes is not None:
            yolo_classes = [name_to_id[name] for name in selected_classes if name in name_to_id]
            run_yolo = bool(yolo_classes)

        detections: list[dict[str, Any]] = []
        if run_yolo and isinstance(self.model, OnnxYolo):
            detections = self.model.detect(frame, yolo_classes, self.confidence, self.iou)
        elif run_yolo:
            predict_kwargs: dict[str, Any] = {
                "source": frame,
                "conf": self.confidence,
                "iou": self.iou,
                "device": self.device,
                "verbose": False,
                "imgsz": self.image_size,
            }
            if yolo_classes:
                predict_kwargs["classes"] = yolo_classes

            results = self.model.predict(**predict_kwargs)
            if len(results) > 0:
                result = results[0]
                boxes = result.boxes
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    class_name = str(self.model.names[cls_id])
                    if selected_classes is not None and class_name not in selected_classes:
                        continue

                    confidence = float(box.conf[0].item())
                    xyxy = box.xyxy[0].cpu().numpy().reshape(-1)
                    x1, y1, x2, y2 = map(int, xyxy[:4])

                    detections.append({
                        "class_name": class_name,
                        "confidence": confidence,
                        "bbox": (x1, y1, x2, y2),
                    })

        if self.learned_confidence:
            height, width = frame.shape[:2]
            minimum_area = height * width * self.learned_confidence_min_box_fraction
            calibrated = []
            for detection in detections:
                x1, y1, x2, y2 = detection["bbox"]
                if ((x2 - x1) * (y2 - y1) < minimum_area
                        or detection["confidence"] >= self.learned_confidence.get(detection["class_name"], 0)):
                    calibrated.append(detection)
            detections = calibrated

        if self.phone_model is not None and (selected_classes is None or "cell phone" in selected_classes):
            detections.extend(self.phone_model.detect(frame, [self._phone_class_id], self.confidence, self.iou))

        # Phát hiện bổ sung QR Code, Thẻ CCCD/Ngân hàng, Hóa đơn, Tài liệu qua OpenCV
        if use_heuristics:
            for detection in self._detect_qr_and_cards(frame, selected_classes):
                detection["source"] = "heuristic"
                detections.append(detection)
        return detections

    def _detect_qr_and_cards(
        self, frame: np.ndarray, selected_classes: Collection[str] | None = None
    ) -> list[dict[str, Any]]:
        """Phát hiện thời gian thực mã QR và các vật thể dạng thẻ/hóa đơn/tài liệu.
        Tối ưu hiệu năng: xử lý trên ảnh thu nhỏ 320px dùng chung kênh xám (grayscale),
        giảm thời gian từ ~13ms xuống ~1.5ms mỗi frame.
        """
        extra: list[dict[str, Any]] = []
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            return extra
        h, w = frame.shape[:2]
        if h < 40 or w < 40:
            return extra
        # Bỏ qua frame đen hoàn toàn (như trong unit test np.zeros) để tránh tốn CPU
        if not np.any(frame):
            return extra

        def want(cls_name: str) -> bool:
            return selected_classes is None or cls_name in selected_classes

        want_qr = want("qr_code")
        want_cards = any(want(c) for c in ("id_card", "credit_card", "receipt", "document"))
        if not want_qr and not want_cards:
            return extra

        if want_qr and self.qr_backend == "zxing":
            extra.extend({"class_name": "qr_code", "confidence": 0.96, "bbox": box} for box in find_qr_regions(frame))
            if not want_cards:
                return extra

        # Thu nhỏ về tối đa 320px để tăng tốc Canny / Morphology / QR
        max_dim = max(w, h)
        if max_dim > 320:
            scale = 320.0 / float(max_dim)
            sw = max(40, int(round(w * scale)))
            sh = max(40, int(round(h * scale)))
            small_bgr = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR)
            inv_scale_x = float(w) / float(sw)
            inv_scale_y = float(h) / float(sh)
        else:
            scale = 1.0
            sw, sh = w, h
            small_bgr = frame
            inv_scale_x = 1.0
            inv_scale_y = 1.0

        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        # The OpenCV geometry-only scanner runs only when selected explicitly.
        if want_qr and self.qr_backend == "opencv":
            qr_det = getattr(self, "_qr_detector", None)
            if qr_det is None:
                qr_det = cv2.QRCodeDetector()
                self._qr_detector = qr_det
            # Multi and single use different search paths. The single path still
            # catches some isolated symbols that multi misses on downscaled frames.
            found, symbols = qr_det.detectMulti(small_gray)
            if not found or symbols is None:
                found, points = qr_det.detect(small_gray)
                symbols = (points,) if found and points is not None else ()
            for points in symbols:
                pts_arr = np.asarray(points, dtype=np.float32).reshape(-1, 2)
                qx1 = int(np.clip(np.min(pts_arr[:, 0]), 0, sw - 1))
                qy1 = int(np.clip(np.min(pts_arr[:, 1]), 0, sh - 1))
                qx2 = int(np.clip(np.max(pts_arr[:, 0]), 0, sw - 1))
                qy2 = int(np.clip(np.max(pts_arr[:, 1]), 0, sh - 1))
                qw = qx2 - qx1
                qh = qy2 - qy1
                if (
                    qw >= 16
                    and qh >= 16
                    and 0.55 <= (float(qw) / float(qh)) <= 1.80
                    and (qw * qh) < (sw * sh * 0.30)
                ):
                    qr_roi = small_gray[qy1:qy2, qx1:qx2]
                    if qr_roi.size > 0 and float(np.std(qr_roi)) >= 28.0:
                        x1 = int(np.clip(qx1 * inv_scale_x, 0, w - 1))
                        y1 = int(np.clip(qy1 * inv_scale_y, 0, h - 1))
                        x2 = int(np.clip(qx2 * inv_scale_x, 0, w - 1))
                        y2 = int(np.clip(qy2 * inv_scale_y, 0, h - 1))
                        extra.append({
                            "class_name": "qr_code",
                            "confidence": 0.96,
                            "bbox": (x1, y1, x2, y2),
                        })

        # 2. Phát hiện vật thể hình chữ nhật cầm tay (id_card, credit_card, receipt, document)
        # Cân bằng độ nhạy khi cầm nghiêng trên tay (cho phép góc phối cảnh 3D nhẹ) nhưng vẫn
        # chặn tuyệt đối các đường viền chạm biên màn hình hoặc chứa sắc tố da mặt người.
        if want_cards:
            blurred = cv2.GaussianBlur(small_gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 155)
            k_size = 3 if scale < 1.0 else 5
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            frame_area = float(sw * sh)
            min_w = max(20, int(48 * scale))
            min_h = max(15, int(32 * scale))
            margin_x = max(4, int(sw * 0.015))
            margin_y = max(4, int(sh * 0.015))

            for cnt in contours:
                area = cv2.contourArea(cnt)
                # Thẻ/giấy tờ cầm tay chiếm từ 1.6% đến 34% diện tích khung hình
                if area < frame_area * 0.016 or area > frame_area * 0.34:
                    continue
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.030 * peri, True)
                # Cho phép 4-5 đỉnh lồi (khi ngón tay cầm che nhẹ 1 góc thẻ)
                if not (4 <= len(approx) <= 5) or not cv2.isContourConvex(approx):
                    continue

                rx, ry, rw, rh = cv2.boundingRect(approx)
                if rw < min_w or rh < min_h:
                    continue
                # Loại bỏ các vùng chạm sát biên khung hình (tường, trần nhà, cơ thể người)
                if (
                    rx <= margin_x
                    or ry <= margin_y
                    or (rx + rw) >= (sw - margin_x)
                    or (ry + rh) >= (sh - margin_y)
                ):
                    continue

                # Kiểm tra độ lấp đầy hình chữ nhật xoay (minAreaRect)
                (_, _), (maw, mah), _ = cv2.minAreaRect(cnt)
                min_rect_area = float(maw * mah)
                if min_rect_area <= 0 or (area / min_rect_area) < 0.78:
                    continue
                rect_fill = area / float(rw * rh)
                if rect_fill < 0.68:
                    continue

                if len(approx) == 4:
                    pts = approx.reshape(4, 2).astype(np.float32)
                    max_cos = 0.0
                    for i in range(4):
                        p0 = pts[i]
                        p1 = pts[(i + 1) % 4]
                        p2 = pts[(i + 2) % 4]
                        v1 = p0 - p1
                        v2 = p2 - p1
                        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
                        cos_angle = abs(float(np.dot(v1, v2)) / denom)
                        if cos_angle > max_cos:
                            max_cos = cos_angle
                    # Cho phép góc nghiêng phối cảnh 3D khi cầm thẻ trên tay (|cos| <= 0.32 ~ 90°±18°)
                    if max_cos > 0.32:
                        continue

                # Kiểm tra mật độ nét chữ/chi tiết bên trong lòng thẻ (tránh nhận nhầm mảng tường trắng trơn)
                pad_x = max(2, int(rw * 0.14))
                pad_y = max(2, int(rh * 0.14))
                inner_edges = edges[ry + pad_y : ry + rh - pad_y, rx + pad_x : rx + rw - pad_x]
                if inner_edges.size == 0:
                    continue
                inner_edge_density = float(np.count_nonzero(inner_edges)) / float(
                    inner_edges.size
                )
                if inner_edge_density < 0.016 or inner_edge_density > 0.32:
                    continue

                roi_bgr = small_bgr[ry : ry + rh, rx : rx + rw]
                inner_bgr = roi_bgr[pad_y : rh - pad_y, pad_x : rw - pad_x]
                if inner_bgr.size == 0:
                    continue

                # Loại bỏ tuyệt đối nếu vùng bên trong chứa sắc tố da người (YCrCb skin cluster)
                ycrcb = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2YCrCb)
                cr = ycrcb[:, :, 1]
                cb = ycrcb[:, :, 2]
                skin_mask = (cr >= 135) & (cr <= 172) & (cb >= 77) & (cb <= 127)
                skin_ratio = float(np.count_nonzero(skin_mask)) / float(cr.size)
                if skin_ratio > 0.15:
                    continue

                hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
                mean_sat = float(np.mean(hsv[:, :, 1]))
                mean_val = float(np.mean(hsv[:, :, 2]))
                p75_val = float(np.percentile(hsv[:, :, 2], 75))
                # Bề mặt thẻ/giấy có nền sáng
                if p75_val < 125.0:
                    continue

                aspect = float(rw) / float(rh)
                detected_cls = None
                # Thẻ ngang chuẩn ISO ID-1 (CCCD / Thẻ ngân hàng): tỷ lệ ~ 1.25 - 1.95
                if 1.25 <= aspect <= 1.95 and area < frame_area * 0.28:
                    if mean_sat >= 42.0 and want("credit_card"):
                        detected_cls = "credit_card"
                    elif want("id_card"):
                        detected_cls = "id_card"
                    elif want("credit_card"):
                        detected_cls = "credit_card"
                # Hóa đơn dọc (Receipt): hẹp và cao, nền giấy sáng
                elif (
                    0.36 <= aspect <= 0.75
                    and mean_val >= 145.0
                    and mean_sat <= 55.0
                    and want("receipt")
                ):
                    detected_cls = "receipt"
                # Tài liệu giấy (Document): trang giấy sáng
                elif (
                    0.68 <= aspect <= 1.40
                    and area >= frame_area * 0.05
                    and mean_val >= 145.0
                    and mean_sat <= 55.0
                    and want("document")
                ):
                    detected_cls = "document"

                if detected_cls is not None:
                    conf = min(0.92, round(0.68 + inner_edge_density * 2.2, 2))
                    effective_thresh = min(float(self.confidence), 0.55)
                    if conf >= effective_thresh:
                        x1 = int(round(rx * inv_scale_x))
                        y1 = int(round(ry * inv_scale_y))
                        x2 = int(round((rx + rw) * inv_scale_x))
                        y2 = int(round((ry + rh) * inv_scale_y))
                        extra.append({
                            "class_name": detected_cls,
                            "confidence": conf,
                            "bbox": (x1, y1, x2, y2),
                        })

        if want_cards:
            if scale < 1.0:
                # Area resampling keeps the thin border on reduced, tilted cards.
                card_bgr = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
                card_gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
            else:
                card_bgr, card_gray = small_bgr, small_gray
            for name, (x, y, width, height) in self._printed_regions(card_bgr, card_gray, frame, selected_classes):
                left = int(x * inv_scale_x)
                top = int(y * inv_scale_y)
                right = min(w, int(np.ceil((x + width) * inv_scale_x)))
                bottom = min(h, int(np.ceil((y + height) * inv_scale_y)))
                # The two resamplers can shift an edge by one reduced pixel.
                # Preserve the union when both paths identify the same object.
                box = (left, top, right, bottom)
                for existing in extra:
                    if existing["class_name"] != name:
                        continue
                    a, b, c, d = existing["bbox"]
                    if a <= left and b <= top and c >= right and d >= bottom:
                        break
                    if (max(abs(a - left), abs(c - right)) <= 2 * inv_scale_x
                            and max(abs(b - top), abs(d - bottom)) <= 2 * inv_scale_y):
                        existing["bbox"] = (min(a, left), min(b, top), max(c, right), max(d, bottom))
                        break
                else:
                    extra.append({"class_name": name, "confidence": 0.75, "bbox": box})

        return extra

    @staticmethod
    def _stable_card_contours(gray: np.ndarray) -> Iterator[np.ndarray]:
        """Find printed surfaces whose outline merges with a hand or background edges."""
        source_h, source_w = gray.shape
        # Search the coarse image for a surface, then check the interior print
        # at the original detector resolution in _printed_regions.
        scale = min(1.0, 160 / max(source_w, source_h))
        width, height = max(1, round(source_w * scale)), max(1, round(source_h * scale))
        area = height * width
        if min(width, height) < 12:
            return
        if scale < 1.0:
            gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        to_source = np.float32([source_w / width, source_h / height])
        mser = cv2.MSER_create(min_area=max(12, int(area * 0.005)), max_area=int(area * 0.7))
        regions, boxes = mser.detectRegions(gray)
        seen = set()
        for points, bounds in zip(regions, boxes, strict=True):
            x, y, w, h = bounds
            # MSER ignores the outermost pixel. Reject components spanning the
            # frame (typically the background) before filling holes from print.
            if ((x <= 1 and x + w >= width - 1) or (y <= 1 and y + h >= height - 1)
                    or min(w, h) < 12 or tuple(bounds) in seen):
                continue
            hull = cv2.convexHull(points)
            short, long = sorted(cv2.minAreaRect(hull)[1])
            if short < 12 or not 1.25 <= long / short <= 1.95 or len(points) < 0.72 * short * long:
                continue
            seen.add(tuple(bounds))
            yield np.rint(hull * to_source).astype(np.int32)

    @staticmethod
    def _printed_regions(
        bgr: np.ndarray, gray: np.ndarray, source: np.ndarray, selected_classes: Collection[str] | None,
    ) -> Iterator[tuple[str, tuple[int, int, int, int]]]:
        """Use the oriented sides and interior print of cards and paper."""
        height, width = gray.shape
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 24, 75)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = width * height
        card_enabled = selected_classes is None or bool({"id_card", "credit_card"}.intersection(selected_classes))
        stable_contours = Detector._stable_card_contours(gray) if card_enabled else ()
        for contour in chain(contours, stable_contours):
            x, y, w, h = cv2.boundingRect(contour)
            # A card entering the frame has no visible fourth edge. Close its
            # outline along the image boundary before checking shape and print.
            touches = sum((x == 0, y == 0, x + w == width, y + h == height))
            if touches == 1:
                contour = cv2.convexHull(contour)
            area = cv2.contourArea(contour)
            if area < frame_area * 0.005 or touches > 1:
                continue
            rect = cv2.minAreaRect(contour)
            short, long = sorted(rect[1])
            if short < 12 or not 1.08 <= long / short <= 2.8 or area < 0.83 * short * long:
                continue
            small_paper = short < 20 and h > w
            polygon = cv2.approxPolyDP(contour, 0.028 * cv2.arcLength(contour, True), True)
            if small_paper and len(polygon) != 4:
                hull = cv2.convexHull(contour)
                polygon = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
            if len(polygon) != 4 or not cv2.isContourConvex(polygon):
                continue
            # Sample inside the oriented rectangle so the background and outline
            # do not count as card color or printed detail.
            center = np.asarray(rect[0], dtype=np.float32)
            corners = center + (cv2.boxPoints(rect) - center) * 0.78
            sample_source = bgr
            if small_paper:
                # A narrow slip may be only 12 pixels wide in the contour map.
                # Read its print from the original frame before judging texture.
                corners *= np.float32([source.shape[1] / width, source.shape[0] / height])
                sample_source = source
            sample_width = round(float(np.linalg.norm(corners[1] - corners[0])))
            sample_height = round(float(np.linalg.norm(corners[2] - corners[1])))
            target = np.float32([(0, 0), (sample_width - 1, 0), (sample_width - 1, sample_height - 1)])
            transform = cv2.getAffineTransform(corners[:3], target)
            sample = cv2.warpAffine(sample_source, transform, (sample_width, sample_height))
            saturation = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)[:, :, 1]
            ratio = long / short
            # Clipping the long edge can make a card look nearly square.
            card_shape = ratio <= 1.95 and (ratio >= 1.32 or touches == 1)
            if area > frame_area * 0.28 and not card_shape:
                continue
            gray_sample = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
            if np.median(saturation) >= 42:
                if not card_shape:
                    continue
                name = "credit_card"
            else:
                if w > h and card_shape:
                    name = "id_card"
                elif h > w:
                    name = "receipt" if ratio >= 1.48 else "document"
                else:
                    continue
                # Blank rectangles and ruled sheets can have edges but little
                # character structure. Look for corners inside the paper.
                points = cv2.goodFeaturesToTrack(gray_sample, 8, 0.06, 2)
                if points is None or len(points) < 5:
                    continue
            if selected_classes is not None and name not in selected_classes:
                # Colour and orientation cannot reliably distinguish an ID
                # from a payment card. Protect a card-shaped printed object
                # when the user's other card rule is the only applicable one.
                card_rules = [c for c in ("id_card", "credit_card") if c in selected_classes]
                if not card_rules or not card_shape:
                    continue
                name = card_rules[0]
            detail = cv2.Canny(gray_sample, 10, 30)
            density = np.count_nonzero(detail) / detail.size
            if 0.06 <= density <= 0.45:
                yield name, (x, y, w, h)

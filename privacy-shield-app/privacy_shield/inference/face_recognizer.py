"""
face_recognizer.py — Quản lý phát hiện khuôn mặt (OpenCV YuNet) và trích xuất đặc trưng (ONNX MobileFaceNet)
để hỗ trợ nhận diện và so khớp khuôn mặt thời gian thực, tương thích hoàn toàn với Python 3.13.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import cv2
import numpy as np

from privacy_shield.inference.model_bundle import sha256_file
from privacy_shield.inference.onnx_session import create_onnx_session
from privacy_shield.inference.yunet_onnx import YuNetOnnx
from privacy_shield.logging_config import get_logger
from privacy_shield.storage.biometrics import load_encrypted_template, save_encrypted_array

if TYPE_CHECKING:
    import onnxruntime as ort

logger = get_logger(__name__)
_LOW_LIGHT_FACE_LUT: np.ndarray = np.array(
    [min(255, round(((idx / 255.0) ** 0.45) * 255.0)) for idx in range(256)],
    dtype=np.uint8,
)


class FaceRecognizer:
    _lock: threading.RLock
    threshold: float
    model_dir: Path
    detector_path: Path
    model_path: Path
    registered_face_path: Path
    detector: Any
    optimized_detector: YuNetOnnx | None = None
    ort_session: ort.InferenceSession | None
    input_name: str
    embedding_dimension: int
    registered_embeddings: list[np.ndarray | None]
    _last_input_size: tuple[int, int] | None = None
    _aligned_pose_embeddings: dict[int, np.ndarray]
    _enrollment_backup: tuple[list[np.ndarray | None], dict[int, np.ndarray]] | None = None
    _gallery_cache_key: tuple[object, ...] | None = None
    _gallery_cache: list[np.ndarray]

    def __init__(
        self,
        threshold: float = 1.04,
        model_dir: str | Path = "models",
        registered_face_path: str | Path = "configs/registered_face.npy",
        legacy_template_path: Path | None = None,
        *,
        verification_enabled: bool = True,
        yunet_model: tuple[Any, ...] | None = None,
        liveness_detector: Any | None = None,
        text_detector: Any | None = None,
        device: str | None = None,
        cpu_threads: int = 2,
    ) -> None:
        self._lock = threading.RLock()
        self.threshold = threshold
        self.model_dir = Path(model_dir)
        self.detector_path = self.model_dir / "face_detection_yunet.onnx"
        self.model_path = self.model_dir / "mobilefacenet.onnx"
        self.registered_face_path = Path(registered_face_path)
        self.legacy_template_path = legacy_template_path
        self.verification_enabled = verification_enabled
        self.liveness_detector = liveness_detector
        self.text_detector = text_detector
        self.ort_session = None
        
        self._use_yunet_onnx = yunet_model is not None
        # 1. Đảm bảo các mô hình khuôn mặt đang kích hoạt tồn tại và khớp SHA-256
        self._ensure_models_exist()
        
        if yunet_model is not None:
            self.optimized_detector = YuNetOnnx(*yunet_model)
        else:
            self.detector = cv2.FaceDetectorYN.create(
                model=str(self.detector_path), config="", input_size=(320, 320),
                score_threshold=0.68, nms_threshold=0.3, top_k=50,
            )

        if not verification_enabled:
            self.registered_embeddings = []
            return
        
        # 3. Khởi tạo ONNX Runtime Session cho MobileFaceNet theo đúng cấu hình thiết bị (device)
        self.ort_session = create_onnx_session(
            self.model_path,
            threads=cpu_threads,
            device=device,
            enable_all_optimizations=True,
        )
        logger.info("FaceRecognizer: providers=%s", self.ort_session.get_providers())
            
        self.input_name = self.ort_session.get_inputs()[0].name
        output_shape = self.ort_session.get_outputs()[0].shape
        self.embedding_dimension = (
            int(output_shape[-1]) if isinstance(output_shape[-1], int) else 512
        )
        
        # 4. Tải khuôn mặt đã đăng ký nếu có
        self.registered_embeddings = self.load_registered_face()

    def _get_lock(self) -> threading.RLock:
        """Lazy lock accessor so instances created via __new__ in tests still have a lock."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    # SHA256 checksums đã xác minh cho các phiên bản ONNX model cụ thể
    _MODEL_CHECKSUMS: dict[str, str] = {
        "face_detection_yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "mobilefacenet.onnx": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
    }

    def _ensure_models_exist(self) -> None:
        """Verify the face-model assets enabled in this configuration."""
        paths: list[Path] = []
        if not getattr(self, "_use_yunet_onnx", False):
            paths.append(self.detector_path)
        if self.verification_enabled:
            paths.append(self.model_path)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Thiếu model khuôn mặt cục bộ: {path}")
            if sha256_file(path) != self._MODEL_CHECKSUMS[path.name]:
                raise ValueError(f"Model khuôn mặt không khớp SHA-256: {path.name}")

    # Tọa độ chuẩn 5 điểm landmark ArcFace / InsightFace (112x112)
    _ARCFACE_DST: np.ndarray = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )

    @classmethod
    def align_face(
        cls, frame: np.ndarray, face_object: Sequence[float] | np.ndarray | None
    ) -> np.ndarray | None:
        """Căn chỉnh khuôn mặt về chuẩn 112x112 bằng phép biến đổi đồng dạng 5 điểm landmark (ArcFace norm_crop)."""
        if frame is None or face_object is None or len(face_object) < 14:
            return None
        try:
            kps = np.asarray(face_object[4:14], dtype=np.float32).reshape(5, 2)
            if not np.isfinite(kps).all():
                return None
            matrix, _ = cv2.estimateAffinePartial2D(kps, cls._ARCFACE_DST, method=cv2.LMEDS)
            if matrix is None or not np.isfinite(matrix).all():
                return None
            scale = float(np.linalg.norm(matrix[:, 0]))
            if not (0.05 <= scale <= 20.0):
                return None
            aligned = cv2.warpAffine(
                frame,
                matrix,
                (112, 112),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            return aligned if aligned is not None and aligned.size > 0 else None
        except Exception:
            return None

    def extract_embedding(self, face_img: np.ndarray) -> np.ndarray:
        """Trích xuất vector nhúng 512 chiều từ ảnh khuôn mặt (cắt ra hoặc đã align 112x112)."""
        if self.ort_session is None:
            raise RuntimeError("Xác minh khuôn mặt chưa khả dụng")
        # Tiền xử lý theo chuẩn đầu vào MobileFaceNet: size 112x112, BGR sang RGB, chuẩn hóa [-1, 1]
        face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        if face_rgb.shape[:2] != (112, 112):
            face_resized = cv2.resize(face_rgb, (112, 112), interpolation=cv2.INTER_LINEAR)
        else:
            face_resized = face_rgb

        # Chuẩn hóa về khoảng [-1, 1]
        face_normalized = (face_resized.astype(np.float32) - 127.5) / 128.0

        # Chuyển đổi định dạng từ HWC sang CHW
        face_input = np.transpose(face_normalized, (2, 0, 1))
        # Thêm chiều batch (1, 3, 112, 112)
        face_input = np.expand_dims(face_input, axis=0)

        # Thực thi ONNX inference
        embeddings = self.ort_session.run(None, {self.input_name: face_input})[0]
        embedding: np.ndarray = embeddings[0]

        # L2 Normalize vector nhúng để so khớp khoảng cách Euclidean chính xác
        norm = float(np.linalg.norm(embedding))
        if norm > 0:
            embedding = embedding / norm

        return embedding

    def _run_yunet(self, image: np.ndarray) -> np.ndarray | None:
        ih, iw = image.shape[:2]
        if self.optimized_detector is not None:
            return self.optimized_detector.detect(image)
        if not hasattr(self, "_last_input_size") or self._last_input_size != (iw, ih):
            self.detector.setInputSize((iw, ih))
            self._last_input_size = (iw, ih)
        _, detected = self.detector.detect(image)
        return cast("np.ndarray | None", detected)

    @staticmethod
    def _unrotate_yunet_faces(
        faces: np.ndarray,
        det_w: int,
        det_h: int,
        *,
        clockwise: bool,
    ) -> np.ndarray:
        mapped = faces.copy()
        bx, by, bw, bh = faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 3]
        if clockwise:
            # Image was rotated 90° CW (shape: det_w x det_h); invert back to (det_h x det_w)
            mapped[:, 0] = by
            mapped[:, 1] = det_h - (bx + bw)
            mapped[:, 2] = bh
            mapped[:, 3] = bw
            for k in range(4, 14, 2):
                rx, ry = faces[:, k], faces[:, k + 1]
                mapped[:, k] = ry
                mapped[:, k + 1] = det_h - 1.0 - rx
        else:
            # Image was rotated 90° CCW (shape: det_w x det_h); invert back to (det_h x det_w)
            mapped[:, 0] = det_w - (by + bh)
            mapped[:, 1] = bx
            mapped[:, 2] = bh
            mapped[:, 3] = bw
            for k in range(4, 14, 2):
                rx, ry = faces[:, k], faces[:, k + 1]
                mapped[:, k] = det_w - 1.0 - ry
                mapped[:, k + 1] = rx
        return mapped

    def detect_faces(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Phát hiện tất cả khuôn mặt trong frame bằng YuNet.
        Tối ưu hiệu năng: thu nhỏ ảnh lớn (ví dụ 640x480 -> 320x240) khi chạy YuNet,
        sau đó quy đổi tọa độ bbox và 5 điểm landmark về kích thước gốc (nhanh hơn ~5 lần).
        Trả về danh sách dict chứa coordinates: [xmin, ymin, w, h] (dạng pixel tuyệt đối).
        """
        if frame is None or getattr(frame, "size", 0) == 0 or not np.any(frame):
            return []

        h, w = frame.shape[:2]
        max_dim = max(w, h)
        if max_dim > 416:
            scale = 416.0 / float(max_dim)
            det_w = max(16, int(round(w * scale)))
            det_h = max(16, int(round(h * scale)))
            det_frame = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            inv_scale_x = float(w) / float(det_w)
            inv_scale_y = float(h) / float(det_h)
        else:
            det_w, det_h = w, h
            det_frame = frame
            inv_scale_x = 1.0
            inv_scale_y = 1.0

        liveness = getattr(self, "liveness_detector", None)
        text_det = getattr(self, "text_detector", None)

        def _collect_valid(raw_faces: np.ndarray | None) -> list[dict[str, Any]]:
            accepted: list[dict[str, Any]] = []
            if raw_faces is None:
                return accepted
            for raw_face in raw_faces:
                face = raw_face.copy()
                if inv_scale_x != 1.0 or inv_scale_y != 1.0:
                    face[0:14:2] *= inv_scale_x
                    face[1:14:2] *= inv_scale_y
                xmin, ymin, width, height = face[0:4].astype(int)
                if xmin < 0:
                    width += xmin
                    xmin = 0
                if ymin < 0:
                    height += ymin
                    ymin = 0
                width = min(width, w - xmin)
                height = min(height, h - ymin)
                if width <= 10 or height <= 10:
                    continue
                candidate_bbox = [int(xmin), int(ymin), int(width), int(height)]
                if liveness is not None and not liveness.is_live_human_face(
                    frame,
                    candidate_bbox,
                    face_object=face,
                    text_detector=text_det,
                ):
                    continue
                accepted.append({"bbox": candidate_bbox, "face_object": face})
            return accepted

        results = _collect_valid(self._run_yunet(det_frame))
        probe_frame = det_frame
        if not results and float(det_frame.mean()) < 54.0:
            probe_frame = cv2.LUT(det_frame, _LOW_LIGHT_FACE_LUT)
            results = _collect_valid(self._run_yunet(probe_frame))

        if not results:
            candidates_90: list[tuple[float, np.ndarray]] = []
            for rot_code, is_cw in ((cv2.ROTATE_90_CLOCKWISE, True), (cv2.ROTATE_90_COUNTERCLOCKWISE, False)):
                rot_faces = self._run_yunet(cv2.rotate(probe_frame, rot_code))
                if rot_faces is None or len(rot_faces) == 0:
                    continue
                upright_mask = 0.5 * (rot_faces[:, 5] + rot_faces[:, 7]) < 0.5 * (rot_faces[:, 11] + rot_faces[:, 13])
                valid_rot = rot_faces[upright_mask]
                if len(valid_rot) == 0:
                    continue
                candidates_90.append(
                    (
                        float(np.max(valid_rot[:, 14])),
                        self._unrotate_yunet_faces(valid_rot, det_w, det_h, clockwise=is_cw),
                    )
                )
            for _, unrotated in sorted(candidates_90, key=lambda item: item[0], reverse=True):
                results = _collect_valid(unrotated)
                if results:
                    break

        return results

    def estimate_head_pose(
        self, face_object: Sequence[float] | np.ndarray, *, mirrored: bool = True
    ) -> int:
        """Ước lượng hướng quay đầu ngang (Left/Right/Frontal) và dọc (Pitch) dựa trên tỉ lệ khoảng cách mắt-mũi-miệng.
        Khi `mirrored=True` (khung hình đã lật gương selfie), tỉ lệ ảnh khớp chiều gương;
        khi `mirrored=False` (khung hình gốc không lật gương của V2), đảo chiều trái/phải theo hướng quay thật của người dùng:
          - -2: Cúi/Ngửa đầu (Pitch lỗi)
          - 0: Nhìn thẳng
          - 1: Nghiêng trái
          - 2: Nghiêng phải
        """
        # Tọa độ X của mắt và mũi để ước lượng Yaw (trái/phải)
        x_eye1 = float(face_object[4])
        x_eye2 = float(face_object[6])
        x_nose = float(face_object[8])

        x_min = min(x_eye1, x_eye2)
        x_max = max(x_eye1, x_eye2)

        # Tọa độ Y của mắt, mũi, miệng để ước lượng Pitch (cúi/ngửa)
        y_eye1 = float(face_object[5])
        y_eye2 = float(face_object[7])
        y_nose = float(face_object[9])
        y_mouth1 = float(face_object[11])
        y_mouth2 = float(face_object[13])

        y_eyes = (y_eye1 + y_eye2) / 2.0
        y_mouth = (y_mouth1 + y_mouth2) / 2.0

        d_eyes_nose = y_nose - y_eyes
        d_nose_mouth = y_mouth - y_nose
        v_ratio = d_eyes_nose / (d_nose_mouth + 1e-5)

        # 1. Kiểm tra Pitch (Cúi/Ngửa đầu) trước
        if v_ratio < 0.45 or v_ratio > 1.80:
            pose = -2  # Cúi hoặc ngửa đầu quá nhiều
        # 2. Nếu Pitch hợp lệ, tiếp tục kiểm tra Yaw (Nghiêng trái/phải ~15°-30° tự nhiên)
        elif x_nose < x_min:
            pose = 1  # Nghiêng trái
        elif x_nose > x_max:
            pose = 2  # Nghiêng phải
        else:
            d_left = x_nose - x_min
            d_right = x_max - x_nose
            ratio = d_left / (d_right + 1e-5)

            if ratio < 0.76:
                pose = 1  # Nghiêng trái nhẹ (15°-25°)
            elif ratio > 1.32:
                pose = 2  # Nghiêng phải nhẹ (15°-25°)
            else:
                pose = 0  # Nhìn thẳng

        if not mirrored and pose in (1, 2):
            pose = 3 - pose
        return pose

    def register_face(self, frame: np.ndarray, face_bbox: Sequence[int]) -> bool:
        """Chụp khuôn mặt và lưu làm mẫu mặt thẳng duy nhất (tương thích ngược)."""
        xmin, ymin, w, h = face_bbox
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, int(xmin)), max(0, int(ymin))
        x2, y2 = min(fw, int(xmin + w)), min(fh, int(ymin + h))
        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0:
            return False

        embedding = self.extract_embedding(face_crop)
        with self._get_lock():
            self.registered_embeddings = [embedding]
            self._aligned_pose_embeddings = {}
            self._gallery_cache_key = None
            return self.save_registered_faces()

    def register_face_pose(
        self,
        frame: np.ndarray,
        face_bbox: Sequence[int],
        pose_index: int,
        face_object: Sequence[float] | np.ndarray | None = None,
    ) -> bool:
        """Chụp khuôn mặt từ frame, trích xuất cả vector chuẩn hóa 5-point landmark (ArcFace)
        và vector vùng mặt (crop) cho góc mặt cụ thể (pose_index).
        """
        xmin, ymin, w, h = face_bbox
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, int(xmin)), max(0, int(ymin))
        x2, y2 = min(fw, int(xmin + w)), min(fh, int(ymin + h))
        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0:
            return False
        liveness = getattr(self, "liveness_detector", None)
        if liveness is not None and not liveness.is_live_for_biometrics(
            frame, [x1, y1, x2 - x1, y2 - y1], face_object=face_object
        ):
            return False

        embedding_crop = self.extract_embedding(face_crop)
        embedding_aligned: np.ndarray | None = None
        if face_object is not None:
            aligned_img = self.align_face(frame, face_object)
            if aligned_img is not None:
                embedding_aligned = self.extract_embedding(aligned_img)

        with self._get_lock():
            if not hasattr(self, "registered_embeddings") or not isinstance(
                self.registered_embeddings, list
            ):
                self.registered_embeddings = []
            if not hasattr(self, "_aligned_pose_embeddings") or not isinstance(
                self._aligned_pose_embeddings, dict
            ):
                self._aligned_pose_embeddings = {}

            while len(self.registered_embeddings) <= pose_index:
                self.registered_embeddings.append(None)

            # Lưu vector chính (nếu có aligned thì lưu cả hai khi persist để tương thích cả 2 chế độ)
            self.registered_embeddings[pose_index] = (
                embedding_aligned if embedding_aligned is not None else embedding_crop
            )
            if embedding_aligned is not None:
                self._aligned_pose_embeddings[pose_index] = embedding_crop
            self._gallery_cache_key = None
        logger.info("FaceRecognizer: captured enrollment pose %d", pose_index)
        return True

    def begin_enrollment(self) -> None:
        if not getattr(self, "verification_enabled", True):
            raise RuntimeError("Đăng ký mẫu khuôn mặt chưa khả dụng")
        with self._get_lock():
            if getattr(self, "_enrollment_backup", None) is not None:
                raise RuntimeError("An enrollment is already in progress")
            self._enrollment_backup = (
                self.registered_embeddings,
                getattr(self, "_aligned_pose_embeddings", {}),
            )
            self.registered_embeddings = []
            self._aligned_pose_embeddings = {}
            self._gallery_cache_key = None

    def finish_enrollment(self, *, save: bool) -> bool:
        with self._get_lock():
            backup = getattr(self, "_enrollment_backup", None)
            if backup is None:
                return False
            if save:
                if not self.save_registered_faces():
                    return False
            else:
                self.registered_embeddings, self._aligned_pose_embeddings = backup
                self._gallery_cache_key = None
            self._enrollment_backup = None
            return True

    def save_registered_faces(self) -> bool:
        """Atomically persist validated embeddings and non-identifying metadata."""
        with self._get_lock():
            if not hasattr(self, "registered_embeddings") or not self.registered_embeddings:
                return False

            # Loại bỏ các góc bị quét lỗi (None)
            valid_embeddings = [emb for emb in self.registered_embeddings if emb is not None]
            if not valid_embeddings:
                return False

            # Bổ sung các vector bổ trợ (crop + aligned) nếu được thu thập trong quá trình đăng ký
            extra_crops = list(getattr(self, "_aligned_pose_embeddings", {}).values())
            all_to_save = list(valid_embeddings) + [e for e in extra_crops if e is not None]

            payload = np.asarray(all_to_save, dtype=np.float32)
            if payload.ndim != 2 or payload.shape[-1] != self.embedding_dimension:
                return False
            if not np.isfinite(payload).all():
                return False

            metadata = {
                "schema_version": 1,
                "embedding_dimension": self.embedding_dimension,
                "embedding_count": int(payload.shape[0]),
                "model_sha256": sha256_file(self.model_path),
                "created_at": datetime.now(UTC).isoformat(),
            }
            committed_embeddings: list[np.ndarray | None] = [np.asarray(row).copy() for row in payload]
            self.registered_face_path.parent.mkdir(parents=True, exist_ok=True)
            if not save_encrypted_array(payload, self.registered_face_path, metadata=metadata):
                return False

            self.registered_embeddings = committed_embeddings
            self._aligned_pose_embeddings = {}
            self._gallery_cache_key = None
            logger.info("FaceRecognizer: saved %d enrollment embeddings", len(all_to_save))
            return True

    def load_registered_face(self) -> list[np.ndarray | None]:
        """Tải danh sách vector nhúng các mẫu mặt của chủ sở hữu (có xác minh metadata)."""
        if not getattr(self, "verification_enabled", True):
            return []
        with self._get_lock():
            self._gallery_cache_key = None
            path: Path | None = self.registered_face_path
            if not self.registered_face_path.is_file():
                path = getattr(self, "legacy_template_path", None)
            if path is not None and path.is_file():
                try:
                    embeddings, metadata = load_encrypted_template(path)
                    if embeddings is None:
                        return []
                    if metadata is None:
                        legacy_metadata = path.with_suffix(path.suffix + ".json")
                        if legacy_metadata.is_file():
                            metadata = json.loads(legacy_metadata.read_text(encoding="utf-8"))
                    if metadata is not None:
                        expected_sha = metadata.get("model_sha256")
                        if (
                            expected_sha
                            and hasattr(self, "model_path")
                            and Path(self.model_path).exists()
                        ):
                            actual_sha = sha256_file(self.model_path)
                            if actual_sha != expected_sha:
                                raise ValueError(
                                    f"embedding model_sha256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
                                )
                        meta_dim = metadata.get("embedding_dimension")
                        if meta_dim is not None and int(meta_dim) != self.embedding_dimension:
                            raise ValueError(
                                f"metadata embedding_dimension mismatch ({meta_dim} != {self.embedding_dimension})"
                            )

                    if embeddings.ndim == 1:
                        embeddings = embeddings.reshape(1, -1)
                    if (
                        embeddings.ndim != 2
                        or embeddings.shape[1] != self.embedding_dimension
                        or not np.isfinite(embeddings).all()
                    ):
                        raise ValueError("invalid embedding shape or values")
                    if embeddings.shape[0] == 1:
                        logger.info("FaceRecognizer: loaded 1 enrollment embedding")
                    else:
                        logger.info(
                            "FaceRecognizer: loaded %d enrollment embeddings",
                            embeddings.shape[0],
                        )
                    return [row.astype(np.float32, copy=True) for row in embeddings]
                except Exception as e:
                    logger.warning("FaceRecognizer: enrollment template load failed: %s", e)
            return []

    def delete_registered_faces(self) -> bool:
        """Delete the local biometric template and clear it from memory."""
        with self._get_lock():
            self.registered_embeddings = []
            self._aligned_pose_embeddings = {}
            self._gallery_cache_key = None
            removed = False
            files = [self.registered_face_path, self._metadata_path()]
            legacy = getattr(self, "legacy_template_path", None)
            if legacy is not None:
                files.extend([legacy, legacy.with_suffix(legacy.suffix + ".json")])
            for path in files:
                try:
                    path.unlink()
                    removed = True
                except FileNotFoundError:
                    pass
            return removed

    def _metadata_path(self) -> Path:
        return self.registered_face_path.with_suffix(
            self.registered_face_path.suffix + ".json"
        )

    def _get_gallery_embeddings(self) -> list[np.ndarray]:
        """Tổng hợp bộ mẫu đối sánh gồm các vector gốc + Centroid Prototype + Geodesic Midpoints."""
        lock_fn = getattr(self, "_get_lock", None)
        lock = lock_fn() if callable(lock_fn) else nullcontext()
        with lock:
            if not hasattr(self, "registered_embeddings") or not self.registered_embeddings:
                return []
            valid = [emb for emb in self.registered_embeddings if emb is not None]
            if not valid:
                return []
            extra = [
                emb
                for emb in getattr(self, "_aligned_pose_embeddings", {}).values()
                if emb is not None
            ]
            all_valid = valid + extra
            cache_key = (
                len(all_valid),
                tuple(
                    (int(e.shape[0]), float(e.flat[0]), float(e.flat[-1]), float(e.sum()))
                    for e in all_valid
                    if e.size > 0
                ),
            )
            if (
                getattr(self, "_gallery_cache_key", None) == cache_key
                and hasattr(self, "_gallery_cache")
            ):
                return self._gallery_cache

            gallery: list[np.ndarray] = list(all_valid)
            n = len(all_valid)
            if n >= 2:
                # 1. Global Centroid Prototype (khử nhiễu góc nghiêng trái/phải)
                mean_vec = np.mean(all_valid, axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-6:
                    gallery.append((mean_vec / norm).astype(np.float32))

                # 2. Pairwise Geodesic Midpoints (nội suy mặt cầu đơn vị giữa các góc mặt)
                for i in range(n):
                    for j in range(i + 1, n):
                        mid = all_valid[i] + all_valid[j]
                        mid_norm = float(np.linalg.norm(mid))
                        if mid_norm > 1e-6:
                            gallery.append((mid / mid_norm).astype(np.float32))

            self._gallery_cache_key = cache_key
            self._gallery_cache = gallery
            return gallery

    def verify_face(self, face_embedding: np.ndarray) -> tuple[bool, float]:
        """So khớp vector nhúng hiện tại với bộ mẫu chủ sở hữu (bao gồm Centroid & Geodesic Prototypes).
        Trả về True nếu khoảng cách nhỏ nhất nhỏ hơn ngưỡng threshold.
        """
        gallery = FaceRecognizer._get_gallery_embeddings(self)
        if not gallery:
            return False, 999.0

        distances = [float(np.linalg.norm(face_embedding - reg_emb)) for reg_emb in gallery]
        if not distances:
            return False, 999.0

        min_dist = min(distances)
        is_matched = bool(min_dist < self.threshold)
        return is_matched, float(min_dist)

    def verify_face_region(
        self, frame: np.ndarray, face: dict[str, Any]
    ) -> tuple[bool, float, bool]:
        """Xác thực khuôn mặt đa biểu diễn (Dual-Probe: 5-Point ArcFace Aligned + Bounding-Box Crop).
        Trả về: (is_matched, best_distance, verify_failed)
        """
        xmin, ymin, w, h = face["bbox"]
        fh, fw = frame.shape[:2]
        x1 = max(0, int(xmin))
        y1 = max(0, int(ymin))
        x2 = min(fw, int(xmin + w))
        y2 = min(fh, int(ymin + h))
        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return False, 999.0, True

        liveness = getattr(self, "liveness_detector", None)

        def _confirm_owner_liveness(matched_dist: float) -> tuple[bool, float, bool]:
            if liveness is not None and not liveness.is_live_for_biometrics(
                frame, [x1, y1, x2 - x1, y2 - y1], face_object=face.get("face_object")
            ):
                # Matched owner template, but liveness is below biometric threshold (2D spoof or harsh glare):
                # fail-closed (verify_failed=True) so face_policy masks the face in BOTH owner/stranger policies.
                return False, matched_dist, True
            return True, matched_dist, False

        try:
            candidates: list[np.ndarray] = []
            face_obj = face.get("face_object")
            emb_aligned: np.ndarray | None = None
            dist_aligned = 999.0
            if face_obj is not None:
                aligned_img = self.align_face(frame, face_obj)
                if aligned_img is not None:
                    emb_aligned = self.extract_embedding(aligned_img)
                    if emb_aligned is not None:
                        candidates.append(emb_aligned)
                        is_matched_aligned, dist_aligned = self.verify_face(emb_aligned)
                        if is_matched_aligned and dist_aligned < self.threshold * 0.88:
                            return _confirm_owner_liveness(dist_aligned)

            emb_crop = self.extract_embedding(face_crop)
            if emb_crop is not None:
                if emb_aligned is None or dist_aligned < self.threshold * 1.12:
                    candidates.append(emb_crop)
                    is_matched_crop, dist_crop = self.verify_face(emb_crop)
                    if is_matched_crop and dist_crop < self.threshold * 0.85:
                        return _confirm_owner_liveness(dist_crop)

            # Tổ hợp trung bình cầu (Geodesic Fusion) giữa Crop và Aligned để giảm nhiễu góc nghiêng
            if emb_crop is not None and emb_aligned is not None:
                fused = emb_crop + emb_aligned
                fused_norm = float(np.linalg.norm(fused))
                if fused_norm > 1e-12:
                    candidates.append((fused / fused_norm).astype(np.float32))

            if not candidates:
                return False, 999.0, True

            best_dist = 999.0
            best_matched = False
            for emb in candidates:
                matched, dist = self.verify_face(emb)
                if dist < best_dist:
                    best_dist = dist
                    best_matched = matched

            # Fallback cân bằng sáng cục bộ (CLAHE) khi người dùng ngồi ngược sáng mạnh (trần nhà sáng)
            if not best_matched and face_crop.shape[0] >= 24 and face_crop.shape[1] >= 24:
                lab = cv2.cvtColor(face_crop, cv2.COLOR_BGR2LAB)
                l_chan, a_chan, b_chan = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
                l_eq = clahe.apply(l_chan)
                eq_bgr = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
                emb_eq = self.extract_embedding(eq_bgr)
                if emb_eq is not None:
                    matched_eq, dist_eq = self.verify_face(emb_eq)
                    if dist_eq < best_dist:
                        best_dist = dist_eq
                        best_matched = matched_eq

            if best_matched:
                return _confirm_owner_liveness(best_dist)
            return False, best_dist, False
        except Exception as exc:
            logger.warning("verify_face_region error: %s", exc)
            return False, 999.0, True

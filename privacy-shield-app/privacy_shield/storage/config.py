from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

APP_ROOT: Path = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2])).resolve()
ALLOWED_MASK_MODES: set[str] = {"solid_mask", "mosaic", "gaussian_blur"}


_DEFAULT_CONFIG_REL = Path("configs/default.yaml")


class ConfigLoader:
    config_path: Path
    config: dict[str, Any]

    def __init__(self, config_path: str | Path = "configs/default.yaml") -> None:
        candidate = Path(config_path).expanduser()
        if not candidate.is_absolute():
            bundled = (APP_ROOT / candidate).resolve()
            cwd_candidate = (Path.cwd() / candidate).resolve()
            if getattr(sys, "frozen", False) and candidate == _DEFAULT_CONFIG_REL and bundled.is_file():
                candidate = bundled
            else:
                candidate = cwd_candidate if cwd_candidate.exists() else bundled
        self.config_path = candidate.resolve()
        self.config = {}
        self.load_config()

    def load_config(self) -> None:
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình tại: {self.config_path}")

        with open(self.config_path, encoding="utf-8") as f:
            loaded = yaml.safe_load(f)

        if not isinstance(loaded, dict):
            raise ValueError("Cấu hình gốc phải là một YAML mapping")

        self.config = loaded
        self.validate()

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Lấy cấu hình theo key path dạng 'app.privacy_mode' hoặc 'privacy.mask_mode'.
        """
        keys = key_path.split(".")
        val: Any = self.config
        try:
            for k in keys:
                val = val[k]
            return val
        except (KeyError, TypeError):
            return default

    def resolve_path(self, key_path: str, default: Any = None) -> Path | None:
        """Resolve a configured path against the desktop app root."""
        raw_path = self.get(key_path, default)
        if raw_path is None:
            return None
        path = Path(raw_path).expanduser()
        return path.resolve() if path.is_absolute() else (APP_ROOT / path).resolve()

    def validate(self) -> None:
        """Reject invalid runtime configuration before opening models or cameras."""
        errors: list[str] = []

        def require_positive(key: str) -> None:
            value = self.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                errors.append(f"{key} phải là số > 0")

        for key in ("camera.width", "camera.height", "camera.fps", "model.image_size"):
            require_positive(key)

        for key in ("camera.max_read_failures", "camera.read_retry_delay_ms", "camera.max_frame_age_ms"):
            value = self.get(key, 1)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                errors.append(f"{key} phải là số nguyên >= 1")

        probability_settings = (
            ("model.confidence", None),
            ("model.iou", None),
            ("model.learned_confidence_min_box_fraction", 0.0),
        )
        for key, default in probability_settings:
            value = self.get(key, default)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1:
                errors.append(f"{key} phải nằm trong [0, 1]")

        threads = self.get("model.cpu_threads", 2)
        if not isinstance(threads, int) or isinstance(threads, bool) or not 1 <= threads <= 32:
            errors.append("model.cpu_threads phải là số nguyên từ 1 đến 32")
        if self.get("model.device", "cpu") not in ("cpu", "cuda"):
            errors.append("model.device phải là cpu hoặc cuda")
        learned_confidence = self.get("model.learned_confidence", {})
        if not isinstance(learned_confidence, dict) or any(
            not isinstance(name, str) or not name.strip()
            or type(value) not in (int, float) or not 0 <= value <= 1
            for name, value in learned_confidence.items()
        ):
            errors.append("model.learned_confidence phải ánh xạ tên lớp tới ngưỡng trong [0, 1]")
        phone_reference = self.get("model.phone_reference")
        if (
            isinstance(learned_confidence, dict)
            and isinstance(learned_confidence.get("cell phone"), (int, float))
            and learned_confidence["cell phone"] >= 1.0
            and phone_reference is None
        ):
            errors.append("model.phone_reference là bắt buộc khi model.learned_confidence đặt 'cell phone' >= 1.0")
        if phone_reference is not None:
            if not isinstance(phone_reference, dict):
                errors.append("model.phone_reference phải là mapping")
            else:
                for key in ("path", "manifest_path"):
                    value = phone_reference.get(key)
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f"model.phone_reference.{key} phải là đường dẫn")
                size = phone_reference.get("image_size", 320)
                if type(size) is not int or size < 1:
                    errors.append("model.phone_reference.image_size phải là số nguyên >= 1")
        text_detector = self.get("model.text_detector")
        if text_detector is not None:
            if not isinstance(text_detector, dict):
                errors.append("model.text_detector phải là mapping")
            else:
                for key in ("path", "manifest_path"):
                    value = text_detector.get(key)
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f"model.text_detector.{key} phải là đường dẫn")
        if not isinstance(self.get("privacy.motion_tracking", False), bool):
            errors.append("privacy.motion_tracking phải là true hoặc false")
        if self.get("model.qr_backend", "zxing") not in ("zxing", "opencv"):
            errors.append("model.qr_backend phải là zxing hoặc opencv")
        # Dependency-free dataclasses; imported lazily to keep storage independent of inference.
        from privacy_shield.inference.detection.tuning import DetectorTuning

        try:
            DetectorTuning.from_mapping(self.get("model.tuning"))
        except ValueError as exc:
            errors.append(str(exc))

        if not isinstance(self.get("output.virtual_camera.enabled", False), bool):
            errors.append("output.virtual_camera.enabled phải là true hoặc false")

        backend = self.get("output.virtual_camera.backend")
        if backend not in (None, "obs", "unitycapture", "v4l2loopback"):
            errors.append("output.virtual_camera.backend không hợp lệ")

        for bool_key in (
            "face_recognition.enabled",
            "face_recognition.verification_enabled",
            "face_recognition.mask_owner",
            "face_recognition.mask_stranger",
        ):
            if not isinstance(self.get(bool_key, True), bool):
                errors.append(f"{bool_key} phải là true hoặc false")

        face_thresh = self.get("face_recognition.threshold", 1.15)
        if not isinstance(face_thresh, (int, float)) or isinstance(face_thresh, bool) or face_thresh <= 0:
            errors.append("face_recognition.threshold phải là số > 0")

        yunet_onnx = self.get("face_recognition.yunet_onnx")
        if yunet_onnx is not None:
            if not isinstance(yunet_onnx, dict):
                errors.append("face_recognition.yunet_onnx phải là mapping")
            else:
                path, digest = yunet_onnx.get("path"), yunet_onnx.get("sha256")
                if not isinstance(path, str) or not path.strip():
                    errors.append("face_recognition.yunet_onnx.path phải là đường dẫn")
                if not isinstance(digest, str) or len(digest) != 64 or any(
                    char not in "0123456789abcdef" for char in digest.lower()
                ):
                    errors.append("face_recognition.yunet_onnx.sha256 phải là mã SHA-256")

        face_liveness = self.get("face_recognition.liveness")
        if face_liveness is not None:
            if not isinstance(face_liveness, dict):
                errors.append("face_recognition.liveness phải là mapping")
            else:
                for key in ("path", "manifest_path"):
                    value = face_liveness.get(key)
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f"face_recognition.liveness.{key} phải là đường dẫn")
                min_live = face_liveness.get("min_live_prob", 0.50)
                if not isinstance(min_live, (int, float)) or isinstance(min_live, bool) or not 0 <= min_live <= 1:
                    errors.append("face_recognition.liveness.min_live_prob phải nằm trong [0, 1]")

        expansion = self.get("privacy.expand_bbox_ratio")
        if (
            not isinstance(expansion, (int, float))
            or isinstance(expansion, bool)
            or not 0 <= expansion <= 1
        ):
            errors.append("privacy.expand_bbox_ratio phải nằm trong [0, 1]")

        for key in ("privacy.hold_frames",):
            value = self.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                errors.append(f"{key} phải là số nguyên >= 1")

        default_mode = self.get("privacy.mask_mode")
        if default_mode not in ALLOWED_MASK_MODES:
            errors.append(f"privacy.mask_mode không hợp lệ: {default_mode!r}")

        presets = self.get("model.class_mask_presets", {})
        if not isinstance(presets, dict) or not presets:
            errors.append("model.class_mask_presets phải là mapping không rỗng")
        elif invalid := {
            name: mode for name, mode in presets.items() if mode not in ALLOWED_MASK_MODES
        }:
            errors.append(f"class mask mode không hợp lệ: {invalid}")

        if errors:
            raise ValueError("Cấu hình không hợp lệ:\n- " + "\n- ".join(errors))

    def set(self, key_path: str, value: Any) -> None:
        """
        Ghi đè cấu hình tạm thời trong bộ nhớ.
        """
        keys = key_path.split(".")
        val = self.config
        for k in keys[:-1]:
            if k not in val or not isinstance(val[k], dict):
                val[k] = {}
            val = val[k]
        val[keys[-1]] = value
